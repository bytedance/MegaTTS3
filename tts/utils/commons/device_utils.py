# Copyright 2025 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Device-aware precision helpers.

The inference code historically wrapped every model call in
``torch.cuda.amp.autocast(dtype=self.precision, enabled=True)`` regardless of
the selected device. On CPU that context is a no-op at best (and a source of
deprecation warnings), and a naive ``torch.amp.autocast('cpu', fp16)``
replacement is actively harmful: FP16 autocast on CPU is poorly supported
and overflow-prone, which corrupts sampling probabilities in the G2P model
(upstream issues #97/#101/#102).

Rule used here: only CUDA gets autocast (with the caller's requested
precision, FP16 by default). Every other device runs in plain FP32.
"""

import contextlib

import torch


def device_type_of(device):
    """Return the device type string ('cuda', 'cpu', 'xpu', ...) for `device`.

    `device` may be None (auto-detect), a string, or a ``torch.device``.
    """
    if device is None:
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(device).type


def resolve_device(device=None):
    """Return `device` unchanged, or auto-detect when it is None."""
    if device is None:
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def precision_for_device(device, precision=torch.float16):
    """Precision that is safe to compute in on `device`.

    FP16 autocast is only kept on CUDA; CPU and other devices use FP32.
    """
    if device_type_of(device) == 'cuda':
        return precision
    return torch.float32


def autocast_for_device(device, precision=torch.float16):
    """Return an autocast context appropriate for `device`.

    On CUDA: ``torch.amp.autocast('cuda', dtype=precision)``.
    Elsewhere: a no-op context (plain FP32 compute).
    """
    if device_type_of(device) == 'cuda':
        return torch.amp.autocast('cuda', dtype=precision, enabled=True)
    return contextlib.nullcontext()


def log_device_info(device, precision):
    """Print a one-line diagnostic so device/build mismatches are obvious."""
    print(
        f"| device={device_type_of(device)} precision={precision} "
        f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"cuda_version={torch.version.cuda}"
    )
