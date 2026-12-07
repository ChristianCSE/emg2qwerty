# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence, Iterable
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]

# TODO(christian) read through this data augmentation & tensors
@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


# shifts channels on writ bands | regularizer | also
# mimics the fact that wristband placement won't always match:
# avoids learning channel indices, avoids reliance on this as a signal
# muscle to index not reliable as requires consistent wristband placement
# still recording muscle to finger, not index to muscle
# note: random enforcement on actual roll shift, else noise would be consistent, making it useless

@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    # nn_fft: 64, hop_length: 16 (2k Hz = 2000 recordings per second, so 1 recording per .5 ms = 0.0005 s)
    #WRONG: 2000 / 16 = 125 hz so 125 per second, so reduced by 16 and to get 2000 recordings we need 4 seconds

    # Tensor: Dimension (..., freq, time), where freq is
    # ``n_fft // 2 + 1`` where ``n_fft`` is the number of
    # Fourier bins, and time is the number of window hops (n_frame).
    # 64 // 2 + 1 = 33 bins
    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft, # number of samples in window (64)
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )
        # temp_spec = self.spectrogram
        # (wrist, electrodes, fbins, T)
        # temp_spec_mean = temp_spec.mean(dim=(0, 1, 3)).tolist()
        # print(f'temp_spec_mean {temp_spec_mean}')

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)

# oneoff script
# specaug.inactive_bins=[32, 31, 30, 29]
def rank_low_power_bins(
    train_sessions: Iterable[np.ndarray],
    k: int,
    log_spectrogram: LogSpectrogram
) -> list[int]:
    to_tensor = ToTensor()
    total_power = torch.zeros(log_spectrogram.n_fft // 2 + 1, dtype=torch.float64)
    with torch.no_grad():
        for session in train_sessions:
            raw = to_tensor(session)
            if raw.shape[0] < log_spectrogram.n_fft:
                continue
            spec = log_spectrogram.spectrogram(raw.movedim(0, -1))
            total_power += spec.sum(dim=(0, 1, 3), dtype=torch.float64)
    if not torch.isfinite(total_power).all() or not (total_power > 0).any():
        raise ValueError("Expected finite, nonzero spectrogram power in training sessions")
    # Each bin has the same observation count, so sums and means rank identically.
    return total_power.argsort(stable=True)[:k].tolist()

# this is just a single window, a single example / sample, a single
# entry in our entire batch
# (T=622 frames, bands=2, electrode_channels=16, freq=33)
@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0
    inactive_frequency_bins: Sequence[int] = ()
    frequency_fill_value: float = -6.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T=622 frames, bands=2, electrode_channels=16, freq=33)
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)
        # (bands=2, electrode_channels=16, freq=33, T=622 frames)
        # separate masks per electrode (treats bands & electrodes as examples)
        # so 32 electrodes, so 32 maskings

        # NOTE: two maskings, but still per electrode
        # for ease just think of the matrix
        # [frequency x frames]
        # so masking a frequency would mask an entire row
        # masking a frame would mask the entire column
        # one frame per 8 ms, but a frame is 32 ms

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # per electrode masking
        if len(self.inactive_frequency_bins) > 0:
            # (C, freq, T) freq_bin = -2
            num_bins = x.shape[-2]
            for freq_bin in self.inactive_frequency_bins:
                if freq_bin < 0 or freq_bin >= num_bins:
                    raise ValueError("out of range frequency bin")
            x = x.clone()
            x[...,list(self.inactive_frequency_bins),:] = self.frequency_fill_value
            # don't do additional masking!
            return x.movedim(-1,0)


        # number of frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=self.mask_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)

# @dataclass
# class ElectrodeAugment:
#     # make these electrodes inactive, essentially masking
#     inactive_electrodes: Sequence[int] = ()
#
#     def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
#         # (T, 2, 16)
#         active_electrodes = tensor.clone()
#         active_electrodes[:, :, list(self.inactive_electrodes)] = 0
#         return active_electrodes

@dataclass
class ElectrodeAugment:
    inactive_left_wrist_electrodes: int = 0
    inactive_right_wrist_electrodes: int = 0

    def __post_init__(self) -> None:
        counts = (
            self.inactive_left_wrist_electrodes,
            self.inactive_right_wrist_electrodes,
        )
        if any(type(count) is not int or not 0 <= count <= 16 for count in counts):
            raise ValueError("Each inactive electrode count must be an integer from 0 to 16")

        rand = np.random.default_rng(1501)
        self.inactive_by_wrist = [
            rand.permutation(16)[:count].tolist() for count in counts
        ]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        masked = tensor.clone()  # (T, 2, 16), wrist axis ordered left, right
        for wrist_index, inactive in enumerate(self.inactive_by_wrist):
            masked[:, wrist_index, inactive] = 0
        return masked