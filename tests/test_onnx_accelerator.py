import pytest

from inference_engine import Device, OnnxAccelerator, OnnxExecutionProvider

TENSORRT: OnnxExecutionProvider = OnnxExecutionProvider.TENSORRT
CUDA: OnnxExecutionProvider = OnnxExecutionProvider.CUDA
COREML: OnnxExecutionProvider = OnnxExecutionProvider.COREML
CPU: OnnxExecutionProvider = OnnxExecutionProvider.CPU
CPU_ONLY: frozenset[OnnxExecutionProvider] = frozenset({CPU})
APPLE: frozenset[OnnxExecutionProvider] = frozenset({COREML, CPU})
EVERY_PROVIDER: frozenset[OnnxExecutionProvider] = frozenset(OnnxExecutionProvider)
EXPECTED_CHAINS: dict[tuple[OnnxAccelerator, Device], tuple[OnnxExecutionProvider, ...] | None] = {
    (OnnxAccelerator.AUTO, Device.AUTO): (CUDA, CPU),
    (OnnxAccelerator.AUTO, Device.CPU): (CPU,),
    (OnnxAccelerator.AUTO, Device.CUDA): (CUDA, CPU),
    (OnnxAccelerator.AUTO, Device.MPS): (COREML, CPU),
    (OnnxAccelerator.TENSORRT, Device.AUTO): (TENSORRT, CUDA, CPU),
    (OnnxAccelerator.TENSORRT, Device.CPU): None,
    (OnnxAccelerator.TENSORRT, Device.CUDA): (TENSORRT, CUDA, CPU),
    (OnnxAccelerator.TENSORRT, Device.MPS): None,
    (OnnxAccelerator.CUDA, Device.AUTO): (CUDA, CPU),
    (OnnxAccelerator.CUDA, Device.CPU): None,
    (OnnxAccelerator.CUDA, Device.CUDA): (CUDA, CPU),
    (OnnxAccelerator.CUDA, Device.MPS): None,
    (OnnxAccelerator.COREML, Device.AUTO): (COREML, CPU),
    (OnnxAccelerator.COREML, Device.CPU): None,
    (OnnxAccelerator.COREML, Device.CUDA): None,
    (OnnxAccelerator.COREML, Device.MPS): (COREML, CPU),
    (OnnxAccelerator.CPU, Device.AUTO): (CPU,),
    (OnnxAccelerator.CPU, Device.CPU): (CPU,),
    (OnnxAccelerator.CPU, Device.CUDA): None,
    (OnnxAccelerator.CPU, Device.MPS): None,
}


def test_every_accelerator_and_device_is_expected() -> None:
    assert set(EXPECTED_CHAINS) == {(accelerator, device) for accelerator in OnnxAccelerator for device in Device}


@pytest.mark.parametrize(("accelerator", "device"), list(EXPECTED_CHAINS), ids=lambda value: str(value))
def test_chain_of_every_accelerator_on_every_device(accelerator: OnnxAccelerator, device: Device) -> None:
    expected: tuple[OnnxExecutionProvider, ...] | None = EXPECTED_CHAINS[(accelerator, device)]
    if expected is None:
        assert device not in accelerator.devices
        with pytest.raises(ValueError, match=f"accelerator {accelerator} cannot run on device {device}"):
            accelerator.providers(device, EVERY_PROVIDER)
        with pytest.raises(ValueError, match="cannot run"):
            accelerator.check_device(device)
        return
    assert device in accelerator.devices
    accelerator.check_device(device)
    assert accelerator.providers(device, EVERY_PROVIDER) == expected
    assert expected[-1] is CPU


@pytest.mark.parametrize(
    ("accelerator", "device", "available", "expected"),
    [
        (OnnxAccelerator.AUTO, Device.AUTO, CPU_ONLY, (CPU,)),
        (OnnxAccelerator.AUTO, Device.AUTO, APPLE, (CPU,)),
        (OnnxAccelerator.AUTO, Device.MPS, APPLE, (COREML, CPU)),
        (OnnxAccelerator.COREML, Device.AUTO, APPLE, (COREML, CPU)),
        (OnnxAccelerator.CPU, Device.AUTO, CPU_ONLY, (CPU,)),
    ],
)
def test_chain_follows_the_offered_providers(
    accelerator: OnnxAccelerator,
    device: Device,
    available: frozenset[OnnxExecutionProvider],
    expected: tuple[OnnxExecutionProvider, ...],
) -> None:
    assert accelerator.providers(device, available) == expected


@pytest.mark.parametrize(
    ("accelerator", "device", "available", "missing"),
    [
        (OnnxAccelerator.AUTO, Device.CUDA, CPU_ONLY, "CUDAExecutionProvider"),
        (OnnxAccelerator.AUTO, Device.MPS, CPU_ONLY, "CoreMLExecutionProvider"),
        (OnnxAccelerator.TENSORRT, Device.CUDA, frozenset({CUDA, CPU}), "TensorrtExecutionProvider"),
        (OnnxAccelerator.TENSORRT, Device.AUTO, frozenset({TENSORRT, CPU}), "CUDAExecutionProvider"),
        (OnnxAccelerator.CUDA, Device.AUTO, APPLE, "CUDAExecutionProvider"),
        (OnnxAccelerator.COREML, Device.MPS, CPU_ONLY, "CoreMLExecutionProvider"),
    ],
)
def test_unoffered_providers_raise(
    accelerator: OnnxAccelerator, device: Device, available: frozenset[OnnxExecutionProvider], missing: str
) -> None:
    with pytest.raises(RuntimeError, match=missing):
        accelerator.providers(device, available)


def test_accelerators_are_written_by_value() -> None:
    assert [accelerator.value for accelerator in OnnxAccelerator] == ["auto", "tensorrt", "cuda", "coreml", "cpu"]
    assert OnnxAccelerator("tensorrt") is OnnxAccelerator.TENSORRT


def test_only_tensorrt_and_cuda_compute_in_cuda_memory() -> None:
    assert {provider for provider in OnnxExecutionProvider if provider.is_cuda} == {TENSORRT, CUDA}
