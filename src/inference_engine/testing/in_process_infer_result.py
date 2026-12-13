from ..array_types import Array


class InProcessInferResult:
    """
    Response of an ``InProcessTritonServer``, read like ``tritonclient``'s ``InferResult``.
    """

    def __init__(self, outputs: dict[str, Array]) -> None:
        """
        Parameters
        ----------
        outputs : dict[str, Array]
            Requested outputs by name.
        """
        self._outputs: dict[str, Array] = outputs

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
            Output values, or None when it was not requested.
        """
        return self._outputs.get(name)
