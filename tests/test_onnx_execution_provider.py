import pytest

from inference_engine import Device, OnnxExecutionProvider

CPU_ONLY: frozenset[OnnxExecutionProvider] = frozenset({OnnxExecutionProvider.CPU})
EVERY_PROVIDER: frozenset[OnnxExecutionProvider] = frozenset(OnnxExecutionProvider)


@pytest.mark.parametrize(
    ("device", "available", "expected"),
    [
        (Device.AUTO, CPU_ONLY, (OnnxExecutionProvider.CPU,)),
        (Device.AUTO, EVERY_PROVIDER, (OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)),
        (Device.CPU, EVERY_PROVIDER, (OnnxExecutionProvider.CPU,)),
        (Device.CUDA, EVERY_PROVIDER, (OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)),
        (Device.MPS, EVERY_PROVIDER, (OnnxExecutionProvider.COREML, OnnxExecutionProvider.CPU)),
    ],
)
def test_providers_follow_the_device(
    device: Device, available: frozenset[OnnxExecutionProvider], expected: tuple[OnnxExecutionProvider, ...]
) -> None:
    assert OnnxExecutionProvider.for_device(device, available) == expected


@pytest.mark.parametrize("device", [Device.CUDA, Device.MPS])
def test_unavailable_gpu_provider_raises(device: Device) -> None:
    with pytest.raises(RuntimeError, match="was requested"):
        OnnxExecutionProvider.for_device(device, CPU_ONLY)


def test_only_tensorrt_and_cuda_compute_in_cuda_memory() -> None:
    assert {provider for provider in OnnxExecutionProvider if provider.is_cuda} == {
        OnnxExecutionProvider.TENSORRT,
        OnnxExecutionProvider.CUDA,
    }
