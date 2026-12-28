from typing import Protocol


class OnnxSessionOptions(Protocol):
    """
    Options an ONNX Runtime session is opened with, as far as ``OnnxModelRuntime`` sets them.

    ONNX Runtime ships no type information, so its options are viewed through this protocol.

    Attributes
    ----------
    graph_optimization_level : object
        Value of ``onnxruntime.GraphOptimizationLevel``.
    """

    graph_optimization_level: object

    def add_free_dimension_override_by_name(self, dim_name: str, dim_value: int) -> None:
        """
        Fix the size of a named dimension of the model.

        Parameters
        ----------
        dim_name : str
            Name of the dimension.
        dim_value : int
            Its size in every run.
        """
        ...
