"""
Task-independent model execution: options, runtimes, tensors on a device and exported models.

Options, settings, export targets and records of exports import without ``torch``; the names that need it are
imported on first access. ONNX Runtime and ``tritonclient`` are imported only when a model is opened.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .array_types import Array
from .export import ExportedModels, JsonObject
from .export.onnx import (
    OnnxExportSettings,
    OnnxExportTarget,
    OnnxRuntimeTarget,
    TritonTarget,
)
from .export.onnx.targets.triton import TritonInstanceKind, TritonModelConfig, TritonModelRepository
from .options import Device, Precision, RuntimeKind
from .runtime_settings import RuntimeSettings
from .runtimes.onnx.options import (
    CoreMLComputeUnits,
    CoreMLModelFormat,
    CoreMLOptions,
    CoreMLSpecializationStrategy,
    CudaArenaExtendStrategy,
    CudaOptions,
    CudnnConvolutionAlgorithmSearch,
    OnnxAccelerator,
    OnnxExecutionProvider,
    OnnxRuntimeOptions,
    TensorRTOptions,
)
from .runtimes.triton import TritonProtocol

if TYPE_CHECKING:
    from .export.onnx.checkpoint_exporter import OnnxCheckpointExporter
    from .export.onnx.checkpoint_source import OnnxCheckpointSource
    from .export.onnx.exporter import OnnxExporter
    from .export.onnx.model_source import OnnxModelSource
    from .runtimes.model_runtime import ModelRuntime
    from .runtimes.onnx.model_runtime import OnnxModelRuntime
    from .runtimes.pytorch import TorchDevicePlacement, TorchModelRuntime
    from .runtimes.triton.model_runtime import TritonModelRuntime
    from .tensors import DeviceConstant, HostDownloader, HostUploader, TensorRowGroups, widest_float_dtype
else:
    _LAZY_MODULES: dict[str, str] = {
        "DeviceConstant": ".tensors",
        "HostDownloader": ".tensors",
        "HostUploader": ".tensors",
        "ModelRuntime": ".runtimes.model_runtime",
        "OnnxCheckpointExporter": ".export.onnx.checkpoint_exporter",
        "OnnxCheckpointSource": ".export.onnx.checkpoint_source",
        "OnnxExportSettings": ".export.onnx",
        "OnnxExportTarget": ".export.onnx",
        "OnnxExporter": ".export.onnx.exporter",
        "OnnxModelRuntime": ".runtimes.onnx.model_runtime",
        "OnnxModelSource": ".export.onnx.model_source",
        "TensorRowGroups": ".tensors",
        "TorchModelRuntime": ".runtimes.pytorch",
        "TorchDevicePlacement": ".runtimes.pytorch",
        "TritonModelRuntime": ".runtimes.triton.model_runtime",
        "widest_float_dtype": ".tensors",
    }

    # Hidden from type checkers, which would otherwise accept any name of this package.
    def __getattr__(name: str) -> object:
        if name not in _LAZY_MODULES:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return getattr(import_module(_LAZY_MODULES[name], __name__), name)


__all__ = [
    "Array",
    "CoreMLComputeUnits",
    "CoreMLModelFormat",
    "CoreMLOptions",
    "CoreMLSpecializationStrategy",
    "CudaArenaExtendStrategy",
    "CudaOptions",
    "CudnnConvolutionAlgorithmSearch",
    "Device",
    "DeviceConstant",
    "ExportedModels",
    "HostDownloader",
    "HostUploader",
    "JsonObject",
    "ModelRuntime",
    "OnnxAccelerator",
    "OnnxCheckpointExporter",
    "OnnxCheckpointSource",
    "OnnxExecutionProvider",
    "OnnxExportSettings",
    "OnnxExportTarget",
    "OnnxExporter",
    "OnnxModelRuntime",
    "OnnxModelSource",
    "OnnxRuntimeOptions",
    "OnnxRuntimeTarget",
    "Precision",
    "RuntimeKind",
    "RuntimeSettings",
    "TensorRTOptions",
    "TensorRowGroups",
    "TorchDevicePlacement",
    "TorchModelRuntime",
    "TritonInstanceKind",
    "TritonModelConfig",
    "TritonModelRepository",
    "TritonModelRuntime",
    "TritonProtocol",
    "TritonTarget",
    "widest_float_dtype",
]
