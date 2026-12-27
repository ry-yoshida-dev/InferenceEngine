"""
Task-independent model execution: options, runtimes, tensors on a device and exported models.

Options, settings, export targets and manifests import without ``torch``; the names that need it are imported on first
access. ONNX Runtime and ``tritonclient`` are imported only when a model is opened.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .array_types import Array
from .export import ExportManifest, ExportManifestFile
from .export.onnx import (
    OnnxDestination,
    OnnxExportSettings,
    OnnxExportTarget,
    OnnxFileTarget,
    TritonRepositoryTarget,
)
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
from .runtimes.triton import TritonInstanceKind, TritonModelConfig, TritonModelRepository, TritonProtocol

if TYPE_CHECKING:
    from .export.onnx.checkpoint_exporter import OnnxCheckpointExporter
    from .export.onnx.checkpoint_source import OnnxCheckpointSource
    from .export.onnx.exporter import OnnxExporter
    from .export.onnx.model_source import OnnxModelSource
    from .runtimes.model_runtime import ModelRuntime
    from .runtimes.onnx.model_runtime import OnnxModelRuntime
    from .runtimes.pytorch import TorchDevicePlacement, TorchModelRuntime
    from .runtimes.triton.model_runtime import TritonModelRuntime
    from .tensors import DeviceConstant, HostDownloader, HostUploader, TensorRowGroups, WidestFloat

    # Former names, kept until every task package has moved to the new ones.
    GraphDestination = OnnxDestination
    GraphExportSettings = OnnxExportSettings
    GraphExportTarget = OnnxExportTarget
    GraphExporter = OnnxCheckpointExporter
    GraphRuntime = ModelRuntime
    OnnxGraphRuntime = OnnxModelRuntime
    TorchGraphRuntime = TorchModelRuntime
    TritonGraphRuntime = TritonModelRuntime
else:
    _LAZY_MODULES: dict[str, str] = {
        "DeviceConstant": ".tensors",
        "HostDownloader": ".tensors",
        "HostUploader": ".tensors",
        "ModelRuntime": ".runtimes.model_runtime",
        "OnnxCheckpointExporter": ".export.onnx.checkpoint_exporter",
        "OnnxCheckpointSource": ".export.onnx.checkpoint_source",
        "OnnxDestination": ".export.onnx",
        "OnnxExportSettings": ".export.onnx",
        "OnnxExportTarget": ".export.onnx",
        "OnnxExporter": ".export.onnx.exporter",
        "OnnxModelRuntime": ".runtimes.onnx.model_runtime",
        "OnnxModelSource": ".export.onnx.model_source",
        "TensorRowGroups": ".tensors",
        "TorchModelRuntime": ".runtimes.pytorch",
        "TorchDevicePlacement": ".runtimes.pytorch",
        "TritonModelRuntime": ".runtimes.triton.model_runtime",
        "WidestFloat": ".tensors",
    }
    _FORMER_NAMES: dict[str, str] = {
        "GraphDestination": "OnnxDestination",
        "GraphExportSettings": "OnnxExportSettings",
        "GraphExportTarget": "OnnxExportTarget",
        "GraphExporter": "OnnxCheckpointExporter",
        "GraphRuntime": "ModelRuntime",
        "OnnxGraphRuntime": "OnnxModelRuntime",
        "TorchGraphRuntime": "TorchModelRuntime",
        "TritonGraphRuntime": "TritonModelRuntime",
    }

    # Hidden from type checkers, which would otherwise accept any name of this package.
    def __getattr__(name: str) -> object:
        current: str = _FORMER_NAMES.get(name, name)
        if current not in _LAZY_MODULES:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return getattr(import_module(_LAZY_MODULES[current], __name__), current)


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
    "ExportManifest",
    "ExportManifestFile",
    "GraphDestination",
    "GraphExportSettings",
    "GraphExportTarget",
    "GraphExporter",
    "GraphRuntime",
    "HostDownloader",
    "HostUploader",
    "ModelRuntime",
    "OnnxAccelerator",
    "OnnxCheckpointExporter",
    "OnnxCheckpointSource",
    "OnnxDestination",
    "OnnxExecutionProvider",
    "OnnxExportSettings",
    "OnnxExportTarget",
    "OnnxExporter",
    "OnnxFileTarget",
    "OnnxGraphRuntime",
    "OnnxModelRuntime",
    "OnnxModelSource",
    "OnnxRuntimeOptions",
    "Precision",
    "RuntimeKind",
    "RuntimeSettings",
    "TensorRTOptions",
    "TensorRowGroups",
    "TorchDevicePlacement",
    "TorchGraphRuntime",
    "TorchModelRuntime",
    "TritonGraphRuntime",
    "TritonInstanceKind",
    "TritonModelConfig",
    "TritonModelRepository",
    "TritonModelRuntime",
    "TritonProtocol",
    "TritonRepositoryTarget",
    "WidestFloat",
]
