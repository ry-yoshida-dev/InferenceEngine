from enum import StrEnum


class OnnxExecutionProvider(StrEnum):
    """
    Hardware backend ONNX Runtime executes a model on, valued by the ONNX Runtime provider name.

    Configurations choose an ``OnnxAccelerator``, from which the providers of a session are derived in priority
    order; this enum names the providers of that chain, e.g. in ``OnnxModelRuntime.providers``.

    Attributes
    ----------
    TENSORRT : str
        NVIDIA TensorRT; builds an engine per GPU on first use. Needs ``onnxruntime-gpu`` with TensorRT.
    CUDA : str
        NVIDIA CUDA. Needs ``onnxruntime-gpu``.
    COREML : str
        Apple Core ML, on the Apple Silicon GPU and Neural Engine, which may compute in reduced precision.
    CPU : str
        CPU; always available.
    """

    TENSORRT = "TensorrtExecutionProvider"
    CUDA = "CUDAExecutionProvider"
    COREML = "CoreMLExecutionProvider"
    CPU = "CPUExecutionProvider"

    @property
    def is_cuda(self) -> bool:
        """
        Whether the provider computes in CUDA device memory, where a session on it takes and returns bound tensors.

        Core ML reads and writes host memory, so it counts as the CPU here.

        Returns
        -------
        bool
            True for TensorRT and CUDA.
        """
        return self in (OnnxExecutionProvider.TENSORRT, OnnxExecutionProvider.CUDA)
