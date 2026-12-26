from collections.abc import Collection
from dataclasses import dataclass, field

from ..options import Device
from .coreml_options import CoreMLOptions
from .cuda_options import CudaOptions
from .onnx_accelerator import OnnxAccelerator
from .onnx_execution_provider import OnnxExecutionProvider
from .tensorrt_options import TensorRTOptions


@dataclass(frozen=True, kw_only=True)
class OnnxRuntimeOptions:
    """
    How ONNX Runtime runs exported graphs: the accelerator and the options of each provider it derives.

    The providers of a session follow from ``accelerator`` and the ``Device`` of the settings (e.g. TensorRT, CUDA,
    then CPU); each provider in that chain takes its options from the field of its name, and the options of providers
    outside the chain are ignored, so a configuration keeps them while switching accelerators. ``cuda`` also applies
    under ``TENSORRT``, whose nodes TensorRT does not take run on CUDA.

    Attributes
    ----------
    accelerator : OnnxAccelerator
        Hardware backend the graphs run on; ``AUTO`` follows the device.
    tensorrt : TensorRTOptions
        Options of the TensorRT provider.
    cuda : CudaOptions
        Options of the CUDA provider.
    coreml : CoreMLOptions
        Options of the Core ML provider.
    """

    accelerator: OnnxAccelerator = OnnxAccelerator.AUTO
    tensorrt: TensorRTOptions = field(default_factory=TensorRTOptions)
    cuda: CudaOptions = field(default_factory=CudaOptions)
    coreml: CoreMLOptions = field(default_factory=CoreMLOptions)

    def session_providers(
        self, device: Device, available: Collection[OnnxExecutionProvider], device_id: int
    ) -> list[tuple[str, dict[str, str]]]:
        """
        List the derived providers with their options, as ``onnxruntime.InferenceSession(providers=...)`` takes them.

        Parameters
        ----------
        device : Device
            Device of the settings.
        available : Collection[OnnxExecutionProvider]
            Providers the installed ONNX Runtime offers.
        device_id : int
            CUDA device index the TensorRT and CUDA providers run on.

        Returns
        -------
        list[tuple[str, dict[str, str]]]
            Provider name and options of every derived provider, in priority order.

        Raises
        ------
        ValueError
            If ``accelerator`` cannot run on ``device`` or ``device_id`` is negative.
        RuntimeError
            If a derived provider is not offered by the installed ONNX Runtime.
        """
        return [
            (str(provider), self.provider_options(provider, device_id))
            for provider in self.accelerator.providers(device, available)
        ]

    def provider_options(self, provider: OnnxExecutionProvider, device_id: int) -> dict[str, str]:
        """
        Write the options of one provider in the string form ONNX Runtime parses.

        Parameters
        ----------
        provider : OnnxExecutionProvider
            Provider of the session.
        device_id : int
            CUDA device index the TensorRT and CUDA providers run on.

        Returns
        -------
        dict[str, str]
            Options keyed by ONNX Runtime option name; empty for the CPU, which runs with its defaults.

        Raises
        ------
        ValueError
            If ``device_id`` is negative.
        """
        match provider:
            case OnnxExecutionProvider.TENSORRT:
                return self.tensorrt.provider_options(device_id)
            case OnnxExecutionProvider.CUDA:
                return self.cuda.provider_options(device_id)
            case OnnxExecutionProvider.COREML:
                return self.coreml.provider_options()
            case OnnxExecutionProvider.CPU:
                return {}
