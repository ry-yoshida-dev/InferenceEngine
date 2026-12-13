from dataclasses import dataclass
from pathlib import Path

from ..graph_runtime import GraphRuntime
from ..options import Device, OnnxExecutionProvider, Precision, RuntimeKind, TritonProtocol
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
        Precision of the model weights and inputs; ``float16`` is GPU only, and exported graphs run in ``float32``
        only.
    runtime : RuntimeKind
        Framework running the model: ``PYTORCH`` loads the checkpoint, ``ONNX`` the exported graphs in ONNX Runtime,
        ``TRITON`` calls the exported graphs served by a Triton Inference Server.
    onnx_providers : tuple[OnnxExecutionProvider, ...]
        ONNX Runtime providers in priority order for ``runtime`` ``ONNX``, e.g. TensorRT, CUDA and CPU; empty takes
        the providers of ``device``.
    triton_url : str
        ``host:port`` of the Triton server for ``runtime`` ``TRITON``, by default port 8000 for HTTP and 8001 for
        gRPC.
    triton_protocol : TritonProtocol
        Protocol to talk to the Triton server.

    Raises
    ------
    ValueError
        If ``runtime`` is ``ONNX`` or ``TRITON`` with a precision other than ``float32``, ``onnx_providers`` repeats
        a provider, or ``triton_url`` is blank.
    """

    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    runtime: RuntimeKind = RuntimeKind.PYTORCH
    onnx_providers: tuple[OnnxExecutionProvider, ...] = ()
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if self.runtime is not RuntimeKind.PYTORCH and self.precision is not Precision.FLOAT32:
            raise ValueError(f"exported ONNX graphs run in float32 only. got {self.precision}")
        _ = self.graph_options

    @property
    def graph_options(self) -> ExportedGraphOptions:
        """
        How exported graphs run: ``onnx_providers``, ``triton_url`` and ``triton_protocol``.

        Returns
        -------
        ExportedGraphOptions
            Options opening the graphs of an export directory.

        Raises
        ------
        ValueError
            If ``onnx_providers`` repeats a provider or ``triton_url`` is blank.
        """
        return ExportedGraphOptions(
            onnx_providers=self.onnx_providers, triton_url=self.triton_url, triton_protocol=self.triton_protocol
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
        """
        return self.graph_options.open(self.runtime, self.device, directory, name)
