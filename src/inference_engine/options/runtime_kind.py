from enum import StrEnum


class RuntimeKind(StrEnum):
    """
    Inference framework a model is executed by.

    Attributes
    ----------
    PYTORCH : str
        The original PyTorch model, run in-process by ``TorchRuntime``.
    ONNX : str
        A model exported to ONNX, run in-process by ONNX Runtime through ``OnnxGraphRuntime``.
    TRITON : str
        A model exported to ONNX and served by a Triton Inference Server, called through ``TritonGraphRuntime``.
    """

    PYTORCH = "pytorch"
    ONNX = "onnx"
    TRITON = "triton"
