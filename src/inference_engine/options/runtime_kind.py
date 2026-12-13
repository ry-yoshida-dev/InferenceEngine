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
    """

    PYTORCH = "pytorch"
    ONNX = "onnx"
