from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .options import Device, Precision, RuntimeKind
from .runtimes.onnx.options import OnnxRuntimeOptions
from .runtimes.triton.protocol import TritonProtocol

if TYPE_CHECKING:
    from .runtimes.model_runtime import ModelRuntime


@dataclass(frozen=True, kw_only=True)
class RuntimeSettings:
    """
    How a task model runs, whatever the model: device, precision, batch size and framework.

    Task settings hold these in a section of their own, so one section serves every model, and a configuration switches
    between PyTorch, ONNX Runtime and Triton without changing anything else. The runtime-specific fields are ignored by
    the other runtimes.

    Attributes
    ----------
    device : Device
        Device to run on.
    precision : Precision
        Precision of the model weights and inputs; ``float16`` is GPU only. Exported models take and return
        ``float32``, so ``ONNX`` and ``TRITON`` need ``float32``: TensorRT computes in reduced precision inside its
        engine with ``onnx_runtime.tensorrt``, and a Triton model with ``TritonModelConfig.tensorrt_precision``.
    batch_size : int
        Most inputs per forward pass, for tasks that run batches of independent inputs.
    runtime : RuntimeKind
        Framework running the model: ``PYTORCH`` loads the checkpoint, ``ONNX`` the exported models in ONNX Runtime,
        ``TRITON`` calls the exported models served by a Triton Inference Server.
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
        If ``batch_size`` is not positive, ``runtime`` is ``ONNX`` or ``TRITON`` with a precision other than
        ``float32``, ``runtime`` is ``ONNX`` with an accelerator that cannot run on ``device``, or ``triton_url`` is
        blank.
    """

    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    batch_size: int = 16
    runtime: RuntimeKind = RuntimeKind.PYTORCH
    onnx_runtime: OnnxRuntimeOptions = field(default_factory=OnnxRuntimeOptions)
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        if self.runtime is not RuntimeKind.PYTORCH and self.precision is not Precision.FLOAT32:
            raise ValueError(
                f"exported models take and return float32, so runtime {self.runtime} needs precision float32. got "
                + f"{self.precision}; for reduced precision inside a TensorRT engine, set "
                + "onnx_runtime.tensorrt.is_fp16_enabled or is_bf16_enabled, or TritonModelConfig.tensorrt_precision "
                + "for Triton."
            )
        if self.runtime is RuntimeKind.ONNX:
            self.onnx_runtime.accelerator.check_device(self.device)
        if not self.triton_url.strip():
            raise ValueError("triton_url must not be blank.")

    def check_exportable(self) -> None:
        """
        Refuse settings that name an export, whose models cannot be exported again.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``.
        """
        if self.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint, with runtime {RuntimeKind.PYTORCH}. got {self.runtime}")

    def open_model(self, directory: Path, name: str) -> "ModelRuntime":
        """
        Open one exported model with ``runtime``, by the name its export target recorded.

        Parameters
        ----------
        directory : Path
            Export directory.
        name : str
            Recorded name of the model: with ``ONNX`` the file ``directory / name`` runs in-process on ``device``,
            with ``TRITON`` the model ``name`` of the server is called, which places its models itself.

        Returns
        -------
        ModelRuntime
            Runtime of the model.

        Raises
        ------
        ValueError
            If ``runtime`` is ``PYTORCH``, which runs no exported model.
        RuntimeError
            If ONNX Runtime lacks a provider of the accelerator.
        """
        match self.runtime:
            case RuntimeKind.PYTORCH:
                raise ValueError("exported models run in ONNX Runtime or Triton, not PyTorch.")
            case RuntimeKind.ONNX:
                # Imported here because the model runtimes need torch, which settings do not.
                from .runtimes.onnx.model_runtime import OnnxModelRuntime

                return OnnxModelRuntime(directory / name, self.device, self.onnx_runtime)
            case RuntimeKind.TRITON:
                from .runtimes.triton.model_runtime import TritonModelRuntime

                return TritonModelRuntime(self.triton_url, name, self.triton_protocol)

    def open_graph(self, directory: Path, name: str) -> "ModelRuntime":
        """
        Open one exported model: the former name of ``open_model``, kept until every task package has moved.

        Parameters
        ----------
        directory : Path
            Export directory.
        name : str
            Recorded name of the model.

        Returns
        -------
        ModelRuntime
            Runtime of the model.
        """
        return self.open_model(directory, name)
