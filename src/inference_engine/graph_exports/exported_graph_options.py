from dataclasses import dataclass, field
from pathlib import Path

from ..graph_runtime import GraphRuntime
from ..graph_runtimes import OnnxGraphRuntime, TritonGraphRuntime
from ..onnx_runtime import OnnxRuntimeOptions
from ..options import Device, RuntimeKind, TritonProtocol


@dataclass(frozen=True, kw_only=True)
class ExportedGraphOptions:
    """
    How exported graphs are run, for each runtime that runs them: ONNX Runtime in-process and the Triton server.

    Task settings carry these fields so a configuration switches between ONNX Runtime and Triton without changing
    anything else; each field is ignored by the other runtime.

    Attributes
    ----------
    onnx_runtime : OnnxRuntimeOptions
        Accelerator and provider options of ONNX Runtime.
    triton_url : str
        ``host:port`` of the Triton server, by default port 8000 for HTTP and 8001 for gRPC.
    triton_protocol : TritonProtocol
        Protocol to talk to the Triton server.

    Raises
    ------
    ValueError
        If ``triton_url`` is blank.
    """

    onnx_runtime: OnnxRuntimeOptions = field(default_factory=OnnxRuntimeOptions)
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if not self.triton_url.strip():
            raise ValueError("triton_url must not be blank.")

    def open(self, runtime: RuntimeKind, device: Device, directory: Path, name: str) -> GraphRuntime:
        """
        Open one exported graph by the name its export target recorded.

        Parameters
        ----------
        runtime : RuntimeKind
            ``ONNX`` to run the file ``directory / name`` in-process, ``TRITON`` to call the model ``name`` of the
            server.
        device : Device
            Device the ONNX Runtime providers are derived for; ignored by Triton, whose server places its models.
        directory : Path
            Export directory.
        name : str
            Recorded name of the graph.

        Returns
        -------
        GraphRuntime
            Runtime of the graph.

        Raises
        ------
        ValueError
            If ``runtime`` is ``PYTORCH``, which runs no exported graph, or the ONNX Runtime accelerator cannot run
            on ``device``.
        """
        match runtime:
            case RuntimeKind.PYTORCH:
                raise ValueError("exported graphs run in ONNX Runtime or Triton, not PyTorch.")
            case RuntimeKind.ONNX:
                return OnnxGraphRuntime(directory / name, device, self.onnx_runtime)
            case RuntimeKind.TRITON:
                return TritonGraphRuntime(self.triton_url, name, self.triton_protocol)
