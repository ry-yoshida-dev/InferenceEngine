from enum import StrEnum


class CoreMLSpecializationStrategy(StrEnum):
    """
    How Core ML specializes the graph for the hardware when it loads (``SpecializationStrategy``).

    Attributes
    ----------
    DEFAULT : str
        Core ML's balance of load time and prediction latency (``Default``).
    FAST_PREDICTION : str
        Favor prediction latency at the cost of a longer load (``FastPrediction``); takes effect from macOS 14.4
        and iOS 17.4, and is ignored with a warning before.
    """

    DEFAULT = "default"
    FAST_PREDICTION = "fast_prediction"

    @property
    def option_value(self) -> str:
        """
        Value of the ONNX Runtime provider option.

        Returns
        -------
        str
            ``Default`` or ``FastPrediction``.
        """
        match self:
            case CoreMLSpecializationStrategy.DEFAULT:
                return "Default"
            case CoreMLSpecializationStrategy.FAST_PREDICTION:
                return "FastPrediction"
