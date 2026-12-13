from typing import Protocol


class OnnxNodeArg(Protocol):
    """
    Input or output of an ONNX Runtime session, as far as ``OnnxGraphRuntime`` reads it.

    ONNX Runtime ships no type information, so its objects are viewed through this protocol.
    """

    @property
    def name(self) -> str:
        """
        Name of the input or output.

        Returns
        -------
        str
            Graph name.
        """
        ...

    @property
    def type(self) -> str:
        """
        Element type, e.g. ``tensor(float)``.

        Returns
        -------
        str
            ONNX Runtime type string.
        """
        ...
