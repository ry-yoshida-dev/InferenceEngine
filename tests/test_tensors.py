import warnings

import numpy as np
import pytest
import torch
from devices import AVAILABLE_DEVICES

from inference_engine import (
    Device,
    DeviceConstant,
    HostDownloader,
    HostUploader,
    Precision,
    TorchDevicePlacement,
    TorchModelRuntime,
    widest_float_dtype,
)


def read_only(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


@pytest.fixture(params=AVAILABLE_DEVICES)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(str(request.param))


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 2.0, 3.0],
        np.array([1.0, 2.0, 3.0]),
        read_only(np.array([1.0, 2.0, 3.0])),
        np.array([3.0, 2.0, 1.0])[::-1],
        np.array([1, 2, 3], dtype=np.uint8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_host_values_are_uploaded(values: np.ndarray | list[float], dtype: torch.dtype, device: torch.device) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tensor: torch.Tensor = HostUploader.tensor(values, dtype, device)
    assert (tensor.dtype, tensor.device.type) == (dtype, device.type)
    assert tensor.tolist() == [1, 2, 3]


def test_uploads_do_not_follow_the_source(device: torch.device) -> None:
    array: np.ndarray = np.ones(100_000, dtype=np.float32)
    uploaded: torch.Tensor = HostUploader.tensor(array, torch.float32, device)
    array[:] = -1.0
    assert bool((uploaded == 1.0).all())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_uploads_to_a_busy_device_do_not_follow_the_source() -> None:
    device: torch.device = torch.device("mps")
    for step in range(1, 11):
        busy: torch.Tensor = torch.rand(1500, 1500, device=device)
        for _ in range(5):
            busy = busy @ busy
        source: torch.Tensor = torch.full((1000,), float(step))
        uploaded: torch.Tensor = HostUploader.move(source, device)
        source.fill_(-1.0)
        assert bool((uploaded == step).all())


def test_copies_to_the_cpu_wait_for_the_device(device: torch.device) -> None:
    for _ in range(5):
        values: torch.Tensor = torch.rand(1000, 1000, device=device)
        for _ in range(5):
            values = values @ values / 1000
        copied: torch.Tensor = HostUploader.move(values, torch.device("cpu"), torch.float64).clone()
        assert torch.equal(copied, values.cpu().double())


def test_move_keeps_a_tensor_already_in_place(device: torch.device) -> None:
    values: torch.Tensor = torch.ones(3, device=device)
    assert HostUploader.move(values, device) is values
    assert HostUploader.move(values, device, torch.float32) is values
    assert HostUploader.move(values, device, torch.float16).dtype == torch.float16


def test_float64_is_converted_before_it_reaches_the_device(device: torch.device) -> None:
    moved: torch.Tensor = HostUploader.move(torch.ones(3, dtype=torch.float64), device, torch.float32)
    assert (moved.dtype, moved.device.type) == (torch.float32, device.type)


def test_gradients_pass_through_a_move(device: torch.device) -> None:
    values: torch.Tensor = torch.ones(3, requires_grad=True)
    torch.autograd.backward(HostUploader.move(values, device).sum())
    assert values.grad is not None


def test_views_share_writable_arrays_only() -> None:
    array: np.ndarray = np.zeros(3)
    HostUploader.view(array)[0] = 1.0
    assert array[0] == 1.0
    constant: np.ndarray = read_only(np.zeros(3))
    HostUploader.view(constant)[0] = 1.0
    assert constant[0] == 0.0
    assert HostUploader.view(np.array(2.0)).shape == ()


def test_widest_float_dtype_is_computable_on_its_device(device: torch.device) -> None:
    dtype: torch.dtype = widest_float_dtype(device)
    assert dtype == (torch.float32 if device.type == "mps" else torch.float64)
    assert float(torch.ones(2, dtype=dtype, device=device).sum()) == 2.0


def test_constants_are_uploaded_once_per_device_and_type(device: torch.device) -> None:
    mean: np.ndarray = np.array([[1.0, 2.0], [3.0, 4.0]])
    constant: DeviceConstant = DeviceConstant(mean)
    mean[:] = 0.0
    uploaded: torch.Tensor = constant.on(device, torch.float32)
    assert uploaded.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert constant.on(device, torch.float32) is uploaded
    assert constant.on(device, torch.int64).dtype == torch.int64


def test_constants_take_numbers_and_a_shape() -> None:
    constant: DeviceConstant = DeviceConstant((0.5, 0.25, 0.125), (1, 3, 1, 1))
    assert constant.on(torch.device("cpu"), torch.float32).shape == (1, 3, 1, 1)
    with pytest.raises(ValueError, match="reshape"):
        DeviceConstant((0.5, 0.25), (1, 3, 1, 1))


def test_constants_first_used_in_inference_mode_serve_training(device: torch.device) -> None:
    constant: DeviceConstant = DeviceConstant((2.0, 3.0))
    with torch.inference_mode():
        constant.on(device, torch.float32)
    weights: torch.Tensor = torch.ones(2, device=device, requires_grad=True)
    torch.autograd.backward((weights * constant.on(device, torch.float32)).sum())
    assert weights.grad is not None
    assert weights.grad.tolist() == [2.0, 3.0]


def test_runtimes_take_float64_and_read_only_inputs(device: torch.device) -> None:
    placement: TorchDevicePlacement = TorchDevicePlacement(Device(device.type), Precision.FLOAT32)
    moved: torch.Tensor = placement.to_model_input(torch.ones(2, dtype=torch.float64))
    assert (moved.dtype, moved.device.type) == (torch.float32, device.type)
    model: TorchModelRuntime = TorchModelRuntime(torch.nn.Identity(), placement, ("input",), ("output",))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.run({"input": read_only(np.ones(2))})["output"].tolist() == [1.0, 1.0]


def test_host_downloader_keeps_values_shapes_and_types(device: torch.device) -> None:
    tensors: list[torch.Tensor] = [
        torch.tensor([True, False, True]),
        torch.tensor([[0.1, float("nan")], [float("inf"), -0.0]], dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.float32),
        torch.tensor(2**53 + 1, dtype=torch.int64),
        torch.arange(6, dtype=torch.float16).reshape(2, 3).T,
    ]
    copies: list[torch.Tensor] = HostDownloader.tensors([tensor.to(device) for tensor in tensors])
    for copy, tensor in zip(copies, tensors, strict=True):
        assert copy.device.type == "cpu"
        torch.testing.assert_close(copy, tensor, rtol=0.0, atol=0.0, equal_nan=True)


def test_host_downloader_needs_a_tensor() -> None:
    with pytest.raises(ValueError, match="at least one tensor"):
        HostDownloader.tensors([])
