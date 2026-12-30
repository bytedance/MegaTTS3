import contextlib

import torch

from tts.utils.commons.device_utils import (
    autocast_for_device,
    device_type_of,
    precision_for_device,
    resolve_device,
)


def test_cpu_uses_fp32_and_noop_autocast():
    assert precision_for_device("cpu", torch.float16) is torch.float32
    ctx = autocast_for_device("cpu", torch.float16)
    assert isinstance(ctx, contextlib.nullcontext)
    with ctx:  # must be enterable on a CPU-only machine
        pass


def test_cuda_keeps_requested_precision():
    assert precision_for_device("cuda", torch.float16) is torch.float16
    ctx = autocast_for_device("cuda", torch.float16)
    # construction must select the CUDA autocast (not entered here: this
    # test host may have no GPU)
    assert type(ctx).__name__ == "autocast"


def test_resolve_and_type_of_device():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device(None) == expected
    assert device_type_of(None) == expected
    assert device_type_of("cpu") == "cpu"
    assert device_type_of(torch.device("cpu")) == "cpu"
