from typing import Protocol


class OnnxValue(Protocol):
    """
    Tensor ONNX Runtime returns from a run with an ``OnnxIOBinding``, as far as ``OnnxModelRuntime`` reads it.

    Only its DLPack protocol is used, so ``torch.from_dlpack`` takes the memory over without a copy, wherever it lies.
    """

    def __dlpack__(self, *, stream: int | None = None) -> object:
        """
        Export the tensor as a DLPack capsule sharing its memory.

        Parameters
        ----------
        stream : int | None
            Stream the consumer reads on; unused by ONNX Runtime.

        Returns
        -------
        object
            DLPack capsule.
        """
        ...

    def __dlpack_device__(self) -> tuple[int, int]:
        """
        Locate the tensor memory.

        Returns
        -------
        tuple[int, int]
            DLPack device type and device index.
        """
        ...
