from typing import Protocol

from ....array_types import Array


class TritonInferResult(Protocol):
    """
    Response to an inference request, as far as ``TritonGraphRuntime`` reads it.

    ``tritonclient`` ships no type information, so its objects are viewed through this protocol.
    """

    def as_numpy(self, name: str) -> Array | None:
        """
        Read an output.

        Parameters
        ----------
        name : str
            Output name.

        Returns
        -------
        Array | None
            Output values, or None when the response lacks the output.
        """
        ...
