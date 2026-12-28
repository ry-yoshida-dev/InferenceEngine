import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from devices import AVAILABLE_DEVICES

from inference_engine import Device, Precision, TorchDevicePlacement


def test_cpu_placement_prepares_models_and_inputs() -> None:
    placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    assert placement.device == torch.device("cpu")
    assert placement.dtype == torch.float32
    assert placement.precision is Precision.FLOAT32
    model: torch.nn.Linear = torch.nn.Linear(2, 2).double()
    placement.prepare_model(model)
    assert not model.training
    assert model.weight.dtype == torch.float32
    assert placement.to_model_input(torch.zeros(1, 2, dtype=torch.float64)).dtype == torch.float32


def test_non_floating_point_inputs_keep_their_dtype() -> None:
    placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    assert placement.to_device(torch.zeros(2, dtype=torch.int64)).dtype == torch.int64


def test_bfloat16_runs_on_the_cpu() -> None:
    placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.BFLOAT16)
    assert placement.dtype == torch.bfloat16
    model: torch.nn.Linear = torch.nn.Linear(2, 2)
    placement.prepare_model(model)
    assert model.weight.dtype == torch.bfloat16
    assert placement.to_model_input(torch.zeros(1, 2)).dtype == torch.bfloat16


def test_auto_device_resolves_to_an_available_device() -> None:
    placement: TorchDevicePlacement = TorchDevicePlacement(Device.AUTO, Precision.FLOAT32)
    assert placement.device.type in {Device.CPU, Device.CUDA, Device.MPS}


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_unavailable_cuda_raises() -> None:
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        TorchDevicePlacement(Device.CUDA, Precision.FLOAT32)


@pytest.mark.skipif(torch.backends.mps.is_available(), reason="MPS is available")
def test_unavailable_mps_raises() -> None:
    with pytest.raises(RuntimeError, match="MPS was requested"):
        TorchDevicePlacement(Device.MPS, Precision.FLOAT32)


def test_float16_on_cpu_raises() -> None:
    with pytest.raises(ValueError, match="float16 precision is not supported on the CPU"):
        TorchDevicePlacement(Device.CPU, Precision.FLOAT16)


@pytest.mark.parametrize("device", AVAILABLE_DEVICES)
def test_complex_buffers_keep_their_imaginary_part(device: str) -> None:
    model: torch.nn.Linear = torch.nn.Linear(2, 2)
    rotations: torch.Tensor = torch.polar(torch.ones(3), torch.arange(3.0))
    model.register_buffer("rotations", rotations.clone())
    model.register_buffer("indices", torch.arange(3))
    TorchDevicePlacement(Device(device), Precision.BFLOAT16).prepare_model(model)
    buffers: dict[str, torch.Tensor] = dict(model.named_buffers())
    assert torch.equal(buffers["rotations"].cpu(), rotations)
    assert buffers["indices"].dtype == torch.int64
    assert (model.weight.dtype, model.weight.device.type) == (torch.bfloat16, device)


@pytest.mark.parametrize("device", [Device.AUTO, Device.CUDA])
def test_cuda_keeps_the_index_of_the_thread_that_placed_the_model(
    monkeypatch: pytest.MonkeyPatch, device: Device
) -> None:
    # As in CUDA, every thread starts on device 0.
    current: threading.local = threading.local()
    current.index = 1
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: getattr(current, "index", 0))
    placement: TorchDevicePlacement = TorchDevicePlacement(device, Precision.FLOAT32)
    with ThreadPoolExecutor(1) as executor:
        assert executor.submit(torch.cuda.current_device).result() == 0
        assert executor.submit(lambda: placement.device).result() == torch.device("cuda", 1)
