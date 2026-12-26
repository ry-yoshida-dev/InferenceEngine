from collections.abc import Collection
from enum import StrEnum

from .device import Device


class OnnxExecutionProvider(StrEnum):
    """
    Hardware backend ONNX Runtime executes a graph on, valued by the ONNX Runtime provider name.

    A session takes providers in priority order and runs every node on the first provider supporting it, so a GPU
    provider is normally followed by ``CPU`` for the nodes the GPU provider lacks.

    Attributes
    ----------
    TENSORRT : str
        NVIDIA TensorRT; builds an engine per GPU on first use. Needs ``onnxruntime-gpu`` with TensorRT.
    CUDA : str
        NVIDIA CUDA. Needs ``onnxruntime-gpu``.
    COREML : str
        Apple Core ML, on the Apple Silicon GPU and Neural Engine, which may compute in reduced precision.
    CPU : str
        CPU; always available.
    """

    TENSORRT = "TensorrtExecutionProvider"
    CUDA = "CUDAExecutionProvider"
    COREML = "CoreMLExecutionProvider"
    CPU = "CPUExecutionProvider"

    @property
    def is_cuda(self) -> bool:
        """
        Whether the provider computes in CUDA device memory, where a session on it takes and returns bound tensors.

        Core ML reads and writes host memory, so it counts as the CPU here.

        Returns
        -------
        bool
            True for TensorRT and CUDA.
        """
        return self in (OnnxExecutionProvider.TENSORRT, OnnxExecutionProvider.CUDA)

    @classmethod
    def for_device(
        cls, device: Device, available: Collection["OnnxExecutionProvider"]
    ) -> tuple["OnnxExecutionProvider", ...]:
        """
        Choose the providers running a graph on a device, in priority order, each GPU one followed by the CPU.

        ``AUTO`` picks CUDA when available and the CPU otherwise; Core ML is used only for an explicit ``MPS``,
        because it may lower the precision. TensorRT is never picked from a device; list it explicitly.

        Parameters
        ----------
        device : Device
            Requested device.
        available : Collection[OnnxExecutionProvider]
            Providers the installed ONNX Runtime offers.

        Returns
        -------
        tuple[OnnxExecutionProvider, ...]
            Providers to open a session with.

        Raises
        ------
        RuntimeError
            If the provider of an explicitly requested GPU is unavailable.
        """
        match device:
            case Device.AUTO:
                return (cls.CUDA, cls.CPU) if cls.CUDA in available else (cls.CPU,)
            case Device.CPU:
                return (cls.CPU,)
            case Device.CUDA:
                if cls.CUDA not in available:
                    raise RuntimeError("CUDA was requested but ONNX Runtime has no CUDA provider.")
                return (cls.CUDA, cls.CPU)
            case Device.MPS:
                if cls.COREML not in available:
                    raise RuntimeError("MPS was requested but ONNX Runtime has no Core ML provider.")
                return (cls.COREML, cls.CPU)
