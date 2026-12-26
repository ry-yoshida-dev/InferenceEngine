from dataclasses import dataclass, field
from pathlib import Path

from ..graph_runtime import GraphRuntime
from ..onnx_runtime import OnnxRuntimeOptions
from ..options import Device, Precision, RuntimeKind, TritonProtocol
from .exported_graph_options import ExportedGraphOptions


@dataclass(frozen=True, kw_only=True)
class RuntimeSettings:
    """
    Where and by which framework a task model runs, the fields every task's settings share.

    Task settings inherit these fields, so a configuration switches between PyTorch, ONNX Runtime and Triton without
    changing anything else, and every task validates them alike. The runtime-specific fields are ignored by the
    other runtimes.

    Attributes
    ----------
    device : Device
        Device to run on.
    precision : Precision
        Precision of the model weights and inputs; ``float16`` is GPU only. Exported graphs take and return
        ``float32``, so ``ONNX`` and ``TRITON`` need ``float32``: TensorRT computes in reduced precision inside its
        engine with ``onnx_runtime.tensorrt``, and a Triton model with ``TritonModelConfig.tensorrt_precision``.
    runtime : RuntimeKind
        Framework running the model: ``PYTORCH`` loads the checkpoint, ``ONNX`` the exported graphs in ONNX Runtime,
        ``TRITON`` calls the exported graphs served by a Triton Inference Server.
    onnx_runtime : OnnxRuntimeOptions
        Accelerator of ONNX Runtime for ``runtime`` ``ONNX``, which must suit ``device`` (``AUTO`` follows it), and
        the options of its providers, e.g. the FP16 and engine cache of TensorRT.
    triton_url : str
        ``host:port`` of the Triton server for ``runtime`` ``TRITON``, by default port 8000 for HTTP and 8001 for
        gRPC.
    triton_protocol : TritonProtocol
        Protocol to talk to the Triton server.

    Raises
    ------
    ValueError
        If ``runtime`` is ``ONNX`` or ``TRITON`` with a precision other than ``float32``, ``runtime`` is ``ONNX``
        with an accelerator that cannot run on ``device``, or ``triton_url`` is blank.
    """

    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    runtime: RuntimeKind = RuntimeKind.PYTORCH
    onnx_runtime: OnnxRuntimeOptions = field(default_factory=OnnxRuntimeOptions)
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if self.runtime is not RuntimeKind.PYTORCH and self.precision is not Precision.FLOAT32:
            raise ValueError(
                f"exported graphs take and return float32, so runtime {self.runtime} needs precision float32. got "
                + f"{self.precision}; for reduced precision inside a TensorRT engine, set "
                + "onnx_runtime.tensorrt.is_fp16_enabled or is_bf16_enabled, or TritonModelConfig.tensorrt_precision "
                + "for Triton."
            )
        if self.runtime is RuntimeKind.ONNX:
            self.onnx_runtime.accelerator.check_device(self.device)
        _ = self.graph_options

    @property
    def graph_options(self) -> ExportedGraphOptions:
        """
        How exported graphs run: ``onnx_runtime``, ``triton_url`` and ``triton_protocol``.

        Returns
        -------
        ExportedGraphOptions
            Options opening the graphs of an export directory.

        Raises
        ------
        ValueError
            If ``triton_url`` is blank.
        """
        return ExportedGraphOptions(
            onnx_runtime=self.onnx_runtime, triton_url=self.triton_url, triton_protocol=self.triton_protocol
        )

    def open_graph(self, directory: Path, name: str) -> GraphRuntime:
        """
        Open one exported graph with ``runtime`` on ``device``.

        Parameters
        ----------
        directory : Path
            Export directory.
        name : str
            Name of the graph, as its export target recorded it.

        Returns
        -------
        GraphRuntime
            Runtime of the graph.

        Raises
        ------
        ValueError
            If ``runtime`` is ``PYTORCH``, which runs no exported graph.
        RuntimeError
            If ONNX Runtime lacks a provider of the accelerator.
        """
        return self.graph_options.open(self.runtime, self.device, directory, name)
