from typing import Protocol

from ....array_types import Array


class TritonInferInput(Protocol):
    """
    Input tensor of an inference request, as far as ``TritonGraphRuntime`` fills it.

    ``tritonclient`` ships no type information, so its objects are viewed through this protocol.
    """

    def set_data_from_numpy(self, input_tensor: Array) -> object:
        """
        Attach the values of the input.

        Parameters
        ----------
        input_tensor : Array
            Values with the shape and type the input was declared with.

        Returns
        -------
        object
            The input itself.
        """
        ...
