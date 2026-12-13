from enum import StrEnum


class Precision(StrEnum):
    """
    Floating-point type the model weights and floating-point inputs are run in; each runtime maps it to its own dtype.

    Attributes
    ----------
    FLOAT32 : str
        Single precision; supported on every device.
    FLOAT16 : str
        Half precision; GPU only. Halves memory and is fast on most GPUs, but large models may overflow.
    BFLOAT16 : str
        Brain floating point; the range of float32 with the memory of float16, so large models stay stable. Runs on
        the CPU and on GPUs supporting it, fastest on GPUs with native support.
    """

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"

    @property
    def is_cpu_supported(self) -> bool:
        """
        Whether models can run in this precision on the CPU.

        Returns
        -------
        bool
            False for ``FLOAT16`` only.
        """
        match self:
            case Precision.FLOAT32 | Precision.BFLOAT16:
                return True
            case Precision.FLOAT16:
                return False
