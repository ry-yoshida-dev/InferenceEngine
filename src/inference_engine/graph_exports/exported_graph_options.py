from dataclasses import dataclass
from pathlib import Path

from ..graph_runtime import GraphRuntime
from ..graph_runtimes import OnnxGraphRuntime, TritonGraphRuntime
from ..options import Device, OnnxExecutionProvider, RuntimeKind, TritonProtocol


@dataclass(frozen=True, kw_only=True)
class ExportedGraphOptions:
    """
    How exported graphs are run, for each runtime that runs them: the ONNX Runtime providers and the Triton server.

    Task settings carry these fields so a configuration switches between ONNX Runtime and Triton without changing
    anything else; each field is ignored by the other runtime.

    Attributes
    ----------
    onnx_providers : tuple[OnnxExecutionProvider, ...]
        ONNX Runtime providers in priority order, e.g. TensorRT, CUDA and CPU; empty takes those of the device.
    triton_url : str
        ``host:port`` of the Triton server, by default port 8000 for HTTP and 8001 for gRPC.
    triton_protocol : TritonProtocol
        Protocol to talk to the Triton server.

    Raises
    ------
    ValueError
        If ``onnx_providers`` repeats a provider or ``triton_url`` is blank.
    """

    onnx_providers: tuple[OnnxExecutionProvider, ...] = ()
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if len(set(self.onnx_providers)) != len(self.onnx_providers):
            raise ValueError(f"onnx_providers must not repeat a provider. got {list(self.onnx_providers)}")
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
            Device whose ONNX Runtime providers run the graph when ``onnx_providers`` is empty.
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
            If ``runtime`` is ``PYTORCH``, which runs no exported graph.
        """
        match runtime:
            case RuntimeKind.PYTORCH:
                raise ValueError("exported graphs run in ONNX Runtime or Triton, not PyTorch.")
            case RuntimeKind.ONNX:
                if self.onnx_providers:
                    return OnnxGraphRuntime(directory / name, self.onnx_providers)
                return OnnxGraphRuntime.on_device(directory / name, device)
            case RuntimeKind.TRITON:
                return TritonGraphRuntime(self.triton_url, name, self.triton_protocol)
