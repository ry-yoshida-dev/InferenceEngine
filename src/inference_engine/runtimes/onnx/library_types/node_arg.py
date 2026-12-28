from collections.abc import Sequence
from typing import Protocol


class OnnxNodeArg(Protocol):
    """
    Input or output of an ONNX Runtime session, as far as ``OnnxModelRuntime`` reads it.

    ONNX Runtime ships no type information, so its objects are viewed through this protocol.
    """

    @property
    def name(self) -> str:
        """
        Name of the input or output.

        Returns
        -------
        str
            Model name.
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

    @property
    def shape(self) -> Sequence[int | str | None]:
        """
        Size of every dimension.

        Returns
        -------
        Sequence[int | str | None]
            A number when fixed, otherwise the name of the dimension, or None without one.
        """
        ...
