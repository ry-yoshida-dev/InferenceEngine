from enum import StrEnum


class CudaArenaExtendStrategy(StrEnum):
    """
    How the memory arena of the ONNX Runtime CUDA provider grows when it runs out (``arena_extend_strategy``).

    Attributes
    ----------
    NEXT_POWER_OF_TWO : str
        Grow in powers of two (``kNextPowerOfTwo``); the ONNX Runtime default, with the fewest allocations.
    SAME_AS_REQUESTED : str
        Grow by exactly the requested size (``kSameAsRequested``); reserves less memory, which suits a
        ``memory_limit_bytes`` close to what the graph needs.
    """

    NEXT_POWER_OF_TWO = "next_power_of_two"
    SAME_AS_REQUESTED = "same_as_requested"

    @property
    def option_value(self) -> str:
        """
        Value of the ONNX Runtime provider option.

        Returns
        -------
        str
            ``kNextPowerOfTwo`` or ``kSameAsRequested``.
        """
        match self:
            case CudaArenaExtendStrategy.NEXT_POWER_OF_TWO:
                return "kNextPowerOfTwo"
            case CudaArenaExtendStrategy.SAME_AS_REQUESTED:
                return "kSameAsRequested"
