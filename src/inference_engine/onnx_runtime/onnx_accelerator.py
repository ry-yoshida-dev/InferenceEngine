from collections.abc import Collection
from enum import StrEnum

from ..options import Device
from .onnx_execution_provider import OnnxExecutionProvider


class OnnxAccelerator(StrEnum):
    """
    Hardware backend ONNX Runtime runs exported graphs on, from which the execution providers are derived.

    ONNX Runtime takes providers in priority order and runs every node on the first provider supporting it, so each
    accelerator is followed by the providers covering the nodes it lacks, down to the CPU. An accelerator other than
    ``AUTO`` must suit the ``Device`` of the settings, which keeps the device of the rest of the pipeline and that of
    the graphs the same.

    Attributes
    ----------
    AUTO : str
        Follow the device: CUDA, then CPU for ``Device.AUTO`` (CUDA only when ONNX Runtime offers it) and
        ``Device.CUDA``, Core ML, then CPU for ``Device.MPS``, and the CPU for ``Device.CPU``. TensorRT is never
        chosen automatically, because it builds an engine for minutes on first use; Core ML only for an explicit
        ``Device.MPS``, because it may compute in reduced precision.
    TENSORRT : str
        NVIDIA TensorRT, then CUDA, then CPU; fastest on NVIDIA GPUs once its engine is built. Needs
        ``onnxruntime-gpu`` with TensorRT and a ``Device`` of ``AUTO`` or ``CUDA``.
    CUDA : str
        NVIDIA CUDA, then CPU. Needs ``onnxruntime-gpu`` and a ``Device`` of ``AUTO`` or ``CUDA``.
    COREML : str
        Apple Core ML, on the Apple Silicon GPU and Neural Engine, then CPU. Needs a ``Device`` of ``AUTO`` or
        ``MPS``.
    CPU : str
        CPU alone. Needs a ``Device`` of ``AUTO`` or ``CPU``.
    """

    AUTO = "auto"
    TENSORRT = "tensorrt"
    CUDA = "cuda"
    COREML = "coreml"
    CPU = "cpu"

    @property
    def devices(self) -> frozenset[Device]:
        """
        Devices this accelerator can run on.

        Returns
        -------
        frozenset[Device]
            Every device for ``AUTO``; otherwise ``Device.AUTO`` and the device the accelerator computes on.
        """
        match self:
            case OnnxAccelerator.AUTO:
                return frozenset(Device)
            case OnnxAccelerator.TENSORRT | OnnxAccelerator.CUDA:
                return frozenset({Device.AUTO, Device.CUDA})
            case OnnxAccelerator.COREML:
                return frozenset({Device.AUTO, Device.MPS})
            case OnnxAccelerator.CPU:
                return frozenset({Device.AUTO, Device.CPU})

    def check_device(self, device: Device) -> None:
        """
        Check that this accelerator can run on a device, before ONNX Runtime is imported.

        Parameters
        ----------
        device : Device
            Device of the settings.

        Raises
        ------
        ValueError
            If ``device`` is not one of ``devices``.
        """
        if device not in self.devices:
            allowed: list[str] = sorted(str(allowed_device) for allowed_device in self.devices)
            raise ValueError(
                f"the ONNX Runtime accelerator {self} cannot run on device {device}; "
                + f"use device {' or '.join(allowed)}, or accelerator {OnnxAccelerator.AUTO}."
            )

    def providers(
        self, device: Device, available: Collection[OnnxExecutionProvider]
    ) -> tuple[OnnxExecutionProvider, ...]:
        """
        Derive the providers a session runs on, in priority order.

        Parameters
        ----------
        device : Device
            Device of the settings.
        available : Collection[OnnxExecutionProvider]
            Providers the installed ONNX Runtime offers.

        Returns
        -------
        tuple[OnnxExecutionProvider, ...]
            Providers to open a session with, the CPU last.

        Raises
        ------
        ValueError
            If this accelerator cannot run on ``device``.
        RuntimeError
            If a derived provider is not offered by the installed ONNX Runtime.
        """
        self.check_device(device)
        accelerator: OnnxAccelerator = self._for_device(device, available)
        chain: tuple[OnnxExecutionProvider, ...] = accelerator._provider_chain()
        unavailable: list[str] = [str(provider) for provider in chain if provider not in available]
        if unavailable:
            raise RuntimeError(
                f"the ONNX Runtime accelerator {accelerator} on device {device} needs the providers {unavailable}, "
                + "which the installed ONNX Runtime does not offer; install onnxruntime-gpu for CUDA and TensorRT, "
                + "or choose another accelerator."
            )
        return chain

    def _for_device(self, device: Device, available: Collection[OnnxExecutionProvider]) -> "OnnxAccelerator":
        if self is not OnnxAccelerator.AUTO:
            return self
        match device:
            case Device.AUTO:
                return OnnxAccelerator.CUDA if OnnxExecutionProvider.CUDA in available else OnnxAccelerator.CPU
            case Device.CPU:
                return OnnxAccelerator.CPU
            case Device.CUDA:
                return OnnxAccelerator.CUDA
            case Device.MPS:
                return OnnxAccelerator.COREML

    def _provider_chain(self) -> tuple[OnnxExecutionProvider, ...]:
        match self:
            case OnnxAccelerator.TENSORRT:
                return (OnnxExecutionProvider.TENSORRT, OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)
            case OnnxAccelerator.CUDA:
                return (OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)
            case OnnxAccelerator.COREML:
                return (OnnxExecutionProvider.COREML, OnnxExecutionProvider.CPU)
            case OnnxAccelerator.CPU:
                return (OnnxExecutionProvider.CPU,)
            case OnnxAccelerator.AUTO:
                raise ValueError("AUTO has no providers of its own; resolve it for a device first.")
