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
            Output values, read-only as those of ``tritonclient``, or None when it was not requested.
        """
        values: Array | None = self._outputs.get(name)
        if values is not None:
            values = values.view()
            values.flags.writeable = False
        return values
