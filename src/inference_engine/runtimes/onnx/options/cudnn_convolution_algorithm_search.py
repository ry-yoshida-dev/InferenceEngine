from enum import StrEnum


class CudnnConvolutionAlgorithmSearch(StrEnum):
    """
    How the ONNX Runtime CUDA provider picks the cuDNN algorithm of each convolution (``cudnn_conv_algo_search``).

    The search runs once for every new input shape, so models taking images of varying sizes search often.

    Attributes
    ----------
    EXHAUSTIVE : str
        Benchmark every algorithm (``EXHAUSTIVE``); the ONNX Runtime default, slowest on the first run of a shape and
        fastest afterwards.
    HEURISTIC : str
        Let cuDNN guess from heuristics (``HEURISTIC``); no benchmarking, for inputs whose shapes keep changing.
    DEFAULT : str
        Always the default algorithm (``DEFAULT``); no search at all, usually the slowest convolutions.
    """

    EXHAUSTIVE = "exhaustive"
    HEURISTIC = "heuristic"
    DEFAULT = "default"

    @property
    def option_value(self) -> str:
        """
        Value of the ONNX Runtime provider option.

        Returns
        -------
        str
            ``EXHAUSTIVE``, ``HEURISTIC`` or ``DEFAULT``.
        """
        match self:
            case CudnnConvolutionAlgorithmSearch.EXHAUSTIVE:
                return "EXHAUSTIVE"
            case CudnnConvolutionAlgorithmSearch.HEURISTIC:
                return "HEURISTIC"
            case CudnnConvolutionAlgorithmSearch.DEFAULT:
                return "DEFAULT"
