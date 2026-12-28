from dataclasses import dataclass

from .....options import Precision
from .instance_kind import TritonInstanceKind


@dataclass(frozen=True, kw_only=True)
class TritonModelConfig:
    """
    Serving options of an ONNX model in a Triton model repository, written as its ``config.pbtxt``.

    The inputs and outputs are not listed: the ONNX Runtime backend of Triton completes them from the model, which
    keeps the dynamic axes of ``OnnxExporter``.

    Attributes
    ----------
    max_batch_size : int
        0 to run every request as sent; a positive value lets the server merge requests into batches of up to this
        size, which needs the first axis of every input and output to be a dynamic batch axis. The server then refuses
        a request of more rows, so it must be at least the ``RuntimeSettings.batch_size`` of the callers.
    instance_kind : TritonInstanceKind
        Hardware the model instances run on.
    instance_count : int
        Number of model instances per GPU, or on the CPU, running requests in parallel.
    tensorrt_precision : Precision | None
        None to run the model with ONNX Runtime alone; a precision to let ONNX Runtime hand the model to TensorRT,
        which builds an engine in ``float32`` or ``float16`` when the model loads. Needs a GPU.

    Raises
    ------
    ValueError
        If ``max_batch_size`` is negative, ``instance_count`` is not positive, ``tensorrt_precision`` is ``bfloat16``,
        or TensorRT is asked for on the CPU.
    """

    max_batch_size: int = 0
    instance_kind: TritonInstanceKind = TritonInstanceKind.AUTO
    instance_count: int = 1
    tensorrt_precision: Precision | None = None

    def __post_init__(self) -> None:
        if self.max_batch_size < 0:
            raise ValueError(f"max_batch_size must not be negative. got {self.max_batch_size}")
        if self.instance_count <= 0:
            raise ValueError(f"instance_count must be positive. got {self.instance_count}")
        if self.tensorrt_precision is Precision.BFLOAT16:
            raise ValueError("TensorRT in Triton builds float32 or float16 engines only.")
        if self.tensorrt_precision is not None and self.instance_kind is TritonInstanceKind.CPU:
            raise ValueError("TensorRT needs a GPU; use another instance_kind or no tensorrt_precision.")

    def render(self, model_name: str) -> str:
        """
        Write the configuration in the protobuf text format Triton reads.

        Parameters
        ----------
        model_name : str
            Name of the model, which must match its directory in the repository.

        Returns
        -------
        str
            Contents of ``config.pbtxt``.
        """
        lines: list[str] = [
            f'name: "{model_name}"',
            'backend: "onnxruntime"',
            f"max_batch_size: {self.max_batch_size}",
            f"instance_group [{{ kind: {self.instance_kind.value}, count: {self.instance_count} }}]",
        ]
        if self.max_batch_size > 0:
            lines.append("dynamic_batching { }")
        if self.tensorrt_precision is not None:
            mode: str = "FP16" if self.tensorrt_precision is Precision.FLOAT16 else "FP32"
            lines.extend(
                [
                    "optimization { execution_accelerators {",
                    "  gpu_execution_accelerator: [{",
                    '    name: "tensorrt"',
                    f'    parameters {{ key: "precision_mode" value: "{mode}" }}',
                    "  }]",
                    "}}",
                ]
            )
        return "\n".join(lines) + "\n"
