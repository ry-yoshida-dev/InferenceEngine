"""
Task-independent model execution: options, runtimes, tensors on a device and exported graphs.

Options, settings, export targets and manifests import without ``torch``; the names that need it are imported on first
access. ONNX Runtime and ``tritonclient`` are imported only when a graph is opened.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .array_types import Array
from .graph_exports import (
    ExportManifest,
    ExportManifestFile,
    GraphDestination,
    GraphExportSettings,
    GraphExportTarget,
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
    from .graph_exports.exporter import GraphExporter
    from .runtimes.graph_runtime import GraphRuntime
    from .runtimes.onnx.exporter import OnnxExporter
    from .runtimes.onnx.graph_runtime import OnnxGraphRuntime
    from .runtimes.pytorch import TorchGraphRuntime, TorchRuntime
    from .runtimes.triton.graph_runtime import TritonGraphRuntime
    from .tensors import DeviceConstant, HostDownload, HostUpload, TensorRowGroups, WidestFloat
else:
    _LAZY_MODULES: dict[str, str] = {
        "DeviceConstant": ".tensors",
        "GraphExporter": ".graph_exports.exporter",
        "GraphRuntime": ".runtimes.graph_runtime",
        "HostDownload": ".tensors",
        "HostUpload": ".tensors",
        "OnnxExporter": ".runtimes.onnx.exporter",
        "OnnxGraphRuntime": ".runtimes.onnx.graph_runtime",
        "TensorRowGroups": ".tensors",
        "TorchGraphRuntime": ".runtimes.pytorch",
        "TorchRuntime": ".runtimes.pytorch",
        "TritonGraphRuntime": ".runtimes.triton.graph_runtime",
        "WidestFloat": ".tensors",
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
    "ExportManifest",
    "ExportManifestFile",
    "GraphDestination",
    "GraphExportSettings",
    "GraphExportTarget",
    "GraphExporter",
    "GraphRuntime",
    "HostDownload",
    "HostUpload",
    "OnnxAccelerator",
    "OnnxExecutionProvider",
    "OnnxExporter",
    "OnnxFileTarget",
    "OnnxGraphRuntime",
    "OnnxRuntimeOptions",
    "Precision",
    "RuntimeKind",
    "RuntimeSettings",
    "TensorRTOptions",
    "TensorRowGroups",
    "TorchGraphRuntime",
    "TorchRuntime",
    "TritonGraphRuntime",
    "TritonInstanceKind",
    "TritonModelConfig",
    "TritonModelRepository",
    "TritonProtocol",
    "TritonRepositoryTarget",
    "WidestFloat",
]
