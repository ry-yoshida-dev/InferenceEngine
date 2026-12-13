from ..array_types import Array


class InProcessInferInput:
    """
    Input tensor of a request to an ``InProcessTritonServer``, declared like ``tritonclient``'s ``InferInput``.
    """

    def __init__(self, name: str, shape: list[int], datatype: str) -> None:
        """
        Parameters
        ----------
        name : str
            Input name.
        shape : list[int]
            Declared shape.
        datatype : str
            Declared Triton data type.
        """
        self.name: str = name
        self.shape: list[int] = shape
        self.datatype: str = datatype
        self.data: Array | None = None

    def set_data_from_numpy(self, input_tensor: Array) -> "InProcessInferInput":
        """
        Attach the values of the input.

        Parameters
        ----------
        input_tensor : Array
            Values.

        Returns
        -------
        InProcessInferInput
            The input itself.
        """
        self.data = input_tensor
        return self
