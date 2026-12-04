# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn
import numpy as np
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels # 32

        # spatial batch dimension: norm by C,
        # computing stats on (N,H,W) slices
        # 16 electrodes per wristband, so 32
        # the N examples get grouped into the 32, so 32 decides the params
        # B & gamma = 2*32 = 64
        # NOTE: Affine inside of this!
        # mthd is written such that it normalizes on the second axes (1 idx axes)
        # (N, C, H, W)
        self.batch_norm = nn.BatchNorm2d(channels) # 32

    # (T=622?, N, bands=2, electrode_channels=16, freq)
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16 electrodes, freq=33)
        assert self.channels == bands * C # allows for reshape to work

        # current: (T=622, N, bands=2, electrode_channels=16, freq)
        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq=33, T)
        x = x.reshape(N, bands * C, freq, T) # (N, 32 electrodes, freq=33, T)

        # every electrode is normalized individually
        # Note: the stats are across the examples, so while an N example
        # has its writs to (freqxT) we actually normalize across example
        # so one normalization (we do 32 in total) is (N,1,freq,T) so
        # all the freqxT matrices for the given channel rec'd all examples
        # slice = [:,c,:,:]
        x = self.batch_norm(x) # (N, 32, freq=33, T)

        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int, # 528 = n_fft // 2 + 1
        mlp_features: Sequence[int], # 384
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        # TODO(christian): how does the SpectrogramNorm work with the then
        # linear projection and relu non linearity
        # would doing a norm before relu help?
        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    # input is one wristband representation
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # (TODO: christian) deep dive on shift & offsets being applied (three)
        # as well as mean pooling
        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        # (T, N, electrode=16, fbin=33 ...) -> (T, N, rotation, electrode=16, fbin=33, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)
        # me: so rather than having 1 fixed channel mapping (0,...,15) we now do 3 shifts
        # but each is its own individual thing (T, N, shift, C)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        # (T,N,elec,fbin)
        # flatten(3) (T,N,rotation,elec*fbin)

        # (T, N, rotation, (elec*fbin=528)
        # 16*33 = 528 = mlp_features
        x = self.mlp(x.flatten(start_dim=3)) #mlp = (528x384)
        # post MLP = (622, 32, 3, 384)

        # Pool over rotations: | mlp_fts = output
        # (T, N, rotation, mlp_features[-1]) -> post avg = (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int, # module.model_config.in_features
        mlp_features: Sequence[int], # module.model_config.mlp_features
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                # input: (T, N, 16, 33)
                # so one forward per band
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                # One MLP per band
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        # output = [622, 32, 384]
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        # [[622, 32, 384], [622, 32, 384]]
        # POST-stacking: [622, 32, 2, 384]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


# temporal convolution: kernel_width = contiguous frames we convolute on
# s=1,p=0, so one cell is 32 frames on one given feature
class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    # 24, 24, 32
    # (input_ch=24, layer_norm_width=24, kernel=(1,32))
    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        # (N, chs, mlp_fts // chs, T) convo (Chout, Chin, 1, kw)
        self.conv2d = nn.Conv2d(
            in_channels=channels, # channels in kernel
            out_channels=channels, # number of individual kernels
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    # (622 frames, 32 examples ,768 fts = 2 bands * mlp_features)
    # 622, 32, 768
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC


        # 24, 32 = (2 * in_fts) = 768

        # num_features // channels == width, so guaranteed to work
        # (T,N,C) -> (N,C,T) -> (N, 24, 32, T) = (32, (24, 32), 622)
        # groups, fts_in_group: so each channel carries different features from the MLP
        # T is column so all time frames & 32 = rows = different activation features from MLP (0-32)
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)

        # in: (32, (24, 32), 622) | k=(1,32) s=1,p=0
        # 622+2(0)-32//1 + 1 = 591
        # 32+2(0)-1//1 + 1 = 32
        # out: (32, 24, 32, 591) = (N, 24 kernels, 32 fts (each containing 24 fts) (from kernel),
        # 591 reframed frames
        # (example, (groups, fts_in_group), time frames) = (32, 24, 32, 591)
        x = self.conv2d(x)
        # deviates from TDS research paper:
        # paper does a layer norm after 2d convo
        x = self.relu(x)



        # reshape (32, 768, 591) 24*32=768
        # movedim (591, 32, 768)
        x = x.reshape(N, C, -1).movedim(-1, 0)

        # Skip connection after downsampling
        T_out = x.shape[0] # time = 591
        # starts backwards from last index and gets 591 entries input = (622 tf,32 ex,768fts)
        # i[-t] = (591, N, C)
        # (591, 32, 768) + (591, N, C) | 591 are contiguous 32 time frames in x but inputs are
        # 622 time frames, which do overlap by 75% (hop = 8 ms and length = 32 ms) but x has
        # 32 frames so 32*32 ms, and hop/stride = 1 frame = 32 ms, 1/32 new frame so 31/33 overlap?
        # but what is this residual connection even doing?
        # -591 => inputs[31:]
        # x[0=>[0:31]] + inputs[31]; x[1=>[1:32]] + inputs[32]
        # 1 frame difference, conv2d moves 1 frame at a time (1x32)
        x = x + inputs[-T_out:] 

        # Layer norm over C = 768 convo fts (24 kernels over the 768 fts from the mlp)
        # the convo works in that a kernel result has its map cell contain 24 of the fts (depth)
        # from the mlp in the convo kernel result 
        return self.layer_norm(x)  # TNC = (591 convoTime, 32 examples, 768 convo_fts)


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int, # 768 = 2 * mlp_features
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            # 4 convolutions
            tds_conv_blocks.extend(
                [
                    # layer_norm = nn.LayerNorm(channels * width)
                    # chs=24, layer_norm_width=32, kernel_w=32
                    # chs = in & out

                    # TNC = (591 convoTime, 32 examples, 768 convo_fts)
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    # TNC = (591 convoTime, 32 examples, 768 convo_fts)
                    # 768
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)

RNN_CLASSES = {
    "lstm": nn.LSTM,
    "gru": nn.GRU,
    "rnn": nn.RNN,
}

class RNNEncoder(nn.Module):
    def __init__(
            self,
            rnn_type: str,
            num_features: int,
            # STM
            hidden_size: int,
            num_layers: int,
            bidirectional: bool,
            dropout: float,
            trim: int) :

        super().__init__()
        rnn_class = RNN_CLASSES.get(rnn_type.lower())
        if rnn_class is None:
            raise ValueError(f"Unsupported rnn type {rnn_type}")
        # LSTM: forget gate, input gate, output gate
        # 4 W's and 4 b's
        # hidden state = STM
        # cell state = LTM
        self.rnn = rnn_class(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout
        )
        self.trim = trim
        # double LSTMs (forward & backward direction)
        factor = 2 if bidirectional else 1
        # more learnable params
        output_size = hidden_size * factor
        self.proj = None
        if output_size == num_features:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Linear(output_size, num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(inputs)
        out = self.proj(out)
        if self.trim:
            return out[self.trim:]
        else:
            return out

class TDSBiLSTMEncoder(nn.Module):
    def __init__(self, tds_convo_encoder: TDSConvEncoder, num_features: int = 768) -> None:
        super().__init__()
        #output: TNC = (591 convoTime, 32 examples, 768 convo_fts)
        self.tds_convo_encoder = tds_convo_encoder
        self.lstm = nn.LSTM(
            input_size= num_features,
            hidden_size= num_features // 2,
            bidirectional= True,
        )

    # (T, N, num_features)
    # [622, 32, 2=stacking both writs * 384]
    def forward(self, x, output_length):
        # output: TNC = (591 convoTime, 32 examples, 768 convo_fts)
        tds_convo_output = self.tds_convo_encoder(x)
        packed_seq = pack_padded_sequence(
            tds_convo_output, output_length, enforce_sorted=False
        )
        out, _ = self.lstm(packed_seq)
        out, _ = pad_packed_sequence(out, total_length=tds_convo_output.size(0))
        return out