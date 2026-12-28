from enum import StrEnum


class CoreMLModelFormat(StrEnum):
    """
    Core ML model format the ONNX Runtime Core ML provider converts the model into (``ModelFormat``).

    Attributes
    ----------
    ML_PROGRAM : str
        ML Program (``MLProgram``), the current format: supports more operators than ``NEURAL_NETWORK``, so fewer
        nodes fall back to the CPU. Needs macOS 12 or iOS 15.
    NEURAL_NETWORK : str
        Neural Network (``NeuralNetwork``), the format Apple deprecated; the ONNX Runtime default, kept for systems
        older than macOS 12.
    """

    ML_PROGRAM = "ml_program"
    NEURAL_NETWORK = "neural_network"

    @property
    def option_value(self) -> str:
        """
        Value of the ONNX Runtime provider option.

        Returns
        -------
        str
            ``MLProgram`` or ``NeuralNetwork``.
        """
        match self:
            case CoreMLModelFormat.ML_PROGRAM:
                return "MLProgram"
            case CoreMLModelFormat.NEURAL_NETWORK:
                return "NeuralNetwork"
