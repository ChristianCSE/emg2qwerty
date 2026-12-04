# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
    RNNEncoder,
)
from emg2qwerty.transforms import Transform


# hparam of the input set?
class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
        test_window_length: int | None = None,
        test_padding: tuple[int, int] = (0,0),
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform
        self.test_window_length = test_window_length
        self.test_padding = test_padding

    def setup(self, stage: str | None = None) -> None:
        # all training files are concatenated toegther
        # one WindowedEMGDataset per training file
        # window = 4 seconds, training file = ~16 minutes, so 150 windows
        # note: we have 16 training files, so 2400 windows


        # cut entire dataset into windows of size 8000 (4 seconds)
        # then concat them. We concat all sessions
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    # window_length: 8000 tds_convo_ctc
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            # TODO(christian): so we shuffle across the entire training set?
            # yes, this concats all windowed training sessions and then shuffles the windows
            # around, so a batch can contain windows from different recording sessions
            # reduces effect of electrode placements since we're shuffling across all sessions
            # so potential shifts in electrode placements on writs is minimized
            # not so much on regularization, more so on gradient and session connection
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

# here is where you should conduct experiments in terms of model structure
class TDSConvCTCModule(pl.LightningModule):
    # as in sheet for experiment setup: one per wrist, 16 per band
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        # tds_conv_ctc.yaml = mlp_features: 2 * 384 = 768
        num_features = self.NUM_BANDS * mlp_features[-1]


        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)

        self.model = nn.Sequential(
            # return: (T, N, bands=2, C=16, freq=33) example is normalized per electrode which is
            # defined as 2*16:
            # so a single channel runs through each example mapped to it
            # so 32 iterations of (N, freq, T) one for each channel
            # 32 different means & vars, and 64 learnable params (B & y)
            # inside: (N, 32, freq, T) so 32 stacked matrices of freq*T spectogram

            # batch (mean & var) per channel. pools over (N,H,W). Reshape
            # (N, bands * electrodes, freq bins, T) | 2d = freq bins, time
            # stats computed per electrode, pooled across frequencies
            # equalize 32 electrodes against each other; doesn't equalize freq bins against each other
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # returns: (T, N, bands=2, mlp_features[-1])
            # in specto: (N,32,33,T)
            # pooling defaults to mean
            # Each band (2) gets a RotationInvariantMLP(in_fts, mlp_fts, pooling=mean, offsets=(-1,0,1))

            # input: (T frames, N windows, band, electrode, freq bins)
            # Note: we've gone through LogSpectrogram data augmentation by this point (log_spectrogram.yaml)
            # Paper: Together with rotation augmentation, aim to improve generalizability
            # across user sessions, mainly due to ban placement between sessions (electrode shifts
            # due to placement)

            # input: (T frames, N ex (windows), band, electrode, freq bins)
            # input: (T, N, 2, 16, 33)

            # (T,N,electrode*fbins=528)(in_ft*mlp_fts) = (mlp_fts)
            # - separately by writs & each wrist iteration moves the band 3 ways
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
                # test turning off
                offsets=(0,)
            ),

            # technically different features since they map to individual wrists, from
            # two different applied projection matrices (affine tf's) 
            # (T, N, num_features) = [622, 32, 2=stacking both writs, 384]
            nn.Flatten(start_dim=2), # [622, 32, 2=stacking both writs * 384]
            # TODO(christian) fully convolutional encoder built using
            #  Time-depth Separable convolution blocks
            # where actually dim reshape occurs (encoder will reduce dims)
            # there's a TDSConv2dBlock done which exec's:
            # conv2d, relu, skip cnxn, downsampling, layer_norm
            # what's the output from above? since that goes into forward
            TDSConvEncoder(
                num_features=num_features, # 768
                block_channels=block_channels,
                # kernel_width: 32  from tds...yml
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            # probabilities
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        # me: exec's sequential model with chosen encoder
        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    # optimizers (hydra configs: adam, lr in base.yaml)
    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


# NOTE: not using tds architecture
class RNNCTCModule(TDSConvCTCModule):
    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        num_layers: int,
        rnn_type: str,
        bidirectional: bool,
        dropout: float,
        trim: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        # pl.LightningDataModule.__init__
        super(TDSConvCTCModule, self).__init__()
        self.save_hyperparameters()
        num_features = self.NUM_BANDS * mlp_features[-1]

        self.model = nn.Sequential(
            # (T,N,bands=2,C=electrodes=16,freq_bins)
            # batch by 32 electrodes
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),

            RNNEncoder(
                rnn_type=rnn_type,
                num_features=num_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=bidirectional,
                dropout=dropout,
                trim=trim,
            ),

            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            # probabilities
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )


class TDSBiLSTCTCMModule(TDSConvCTCModule):
    def __init__(
        self,
        block_channels: Sequence[int],
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        num_layers: int,
        rnn_type: str,
        bidirectional: bool,
        dropout: float,
        trim: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        # pl.LightningDataModule.__init__
        super(TDSConvCTCModule, self).__init__()
        self.save_hyperparameters()
        num_features = self.NUM_BANDS * mlp_features[-1]

        self.model = nn.Sequential(
            # (T,N,bands=2,C=electrodes=16,freq_bins)
            # batch by 32 electrodes
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),

            TDSConvEncoder(
                num_features=num_features,  # 768
                block_channels=block_channels,
                # kernel_width: 32  from tds...yml
                kernel_width=kernel_width,
            ),

            RNNEncoder(
                rnn_type=rnn_type,
                num_features=num_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=bidirectional,
                dropout=dropout,
                trim=trim,
            ),

            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            # probabilities
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )
