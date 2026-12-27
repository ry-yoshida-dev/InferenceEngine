from enum import StrEnum


class CoreMLComputeUnits(StrEnum):
    """
    Hardware Core ML may run a graph on (``MLComputeUnits``), as Apple's ``MLComputeUnits``.

    Attributes
    ----------
    ALL : str
        CPU, GPU and Neural Engine, as Core ML sees fit (``ALL``); the ONNX Runtime default.
    CPU_AND_GPU : str
        CPU and GPU, never the Neural Engine (``CPUAndGPU``).
    CPU_AND_NEURAL_ENGINE : str
        CPU and Neural Engine, never the GPU (``CPUAndNeuralEngine``); needs macOS 13 or iOS 16.
    CPU_ONLY : str
        CPU only (``CPUOnly``), mostly to compare results.
    """

    ALL = "all"
    CPU_AND_GPU = "cpu_and_gpu"
    CPU_AND_NEURAL_ENGINE = "cpu_and_neural_engine"
    CPU_ONLY = "cpu_only"

    @property
    def option_value(self) -> str:
        """
        Value of the ONNX Runtime provider option.

        Returns
        -------
        str
            ``ALL``, ``CPUAndGPU``, ``CPUAndNeuralEngine`` or ``CPUOnly``.
        """
        match self:
            case CoreMLComputeUnits.ALL:
                return "ALL"
            case CoreMLComputeUnits.CPU_AND_GPU:
                return "CPUAndGPU"
            case CoreMLComputeUnits.CPU_AND_NEURAL_ENGINE:
                return "CPUAndNeuralEngine"
            case CoreMLComputeUnits.CPU_ONLY:
                return "CPUOnly"
