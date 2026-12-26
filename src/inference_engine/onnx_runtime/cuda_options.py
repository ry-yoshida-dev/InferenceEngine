from dataclasses import dataclass

from .cuda_arena_extend_strategy import CudaArenaExtendStrategy
from .cudnn_convolution_algorithm_search import CudnnConvolutionAlgorithmSearch


@dataclass(frozen=True, kw_only=True)
class CudaOptions:
    """
    Options of the ONNX Runtime CUDA execution provider, which also runs the nodes TensorRT does not take.

    Each field maps to the provider option of ONNX Runtime 1.32 named in its description; the defaults are those of
    ONNX Runtime.

    Attributes
    ----------
    memory_limit_bytes : int | None
        Most device memory the memory arena of the provider may hold (``gpu_mem_limit``); None sets no limit. Other
        processes and PyTorch share the GPU, so a limit keeps ONNX Runtime from reserving what they need.
    arena_extend_strategy : CudaArenaExtendStrategy
        How the memory arena grows (``arena_extend_strategy``).
    convolution_algorithm_search : CudnnConvolutionAlgorithmSearch
        How the cuDNN algorithm of each convolution is picked (``cudnn_conv_algo_search``).
    is_tf32_enabled : bool
        Let float32 matrix multiplications and convolutions compute in TensorFloat-32 on GPUs from Ampere on
        (``use_tf32``): much faster, with the 10-bit mantissa of float16 inside the products; False keeps full float32.

    Raises
    ------
    ValueError
        If ``memory_limit_bytes`` is not positive.
    """

    memory_limit_bytes: int | None = None
    arena_extend_strategy: CudaArenaExtendStrategy = CudaArenaExtendStrategy.NEXT_POWER_OF_TWO
    convolution_algorithm_search: CudnnConvolutionAlgorithmSearch = CudnnConvolutionAlgorithmSearch.EXHAUSTIVE
    is_tf32_enabled: bool = True

    def __post_init__(self) -> None:
        if self.memory_limit_bytes is not None and self.memory_limit_bytes <= 0:
            raise ValueError(f"memory_limit_bytes must be positive. got {self.memory_limit_bytes}")

    def provider_options(self, device_id: int) -> dict[str, str]:
        """
        Write the provider options of a CUDA session in the string form ONNX Runtime parses.

        Booleans are written ``1`` or ``0``; the option of a None field is left out, taking the ONNX Runtime default.

        Parameters
        ----------
        device_id : int
            CUDA device index the session runs on.

        Returns
        -------
        dict[str, str]
            Options keyed by ONNX Runtime option name.

        Raises
        ------
        ValueError
            If ``device_id`` is negative.
        """
        if device_id < 0:
            raise ValueError(f"device_id must not be negative. got {device_id}")
        options: dict[str, str] = {
            "device_id": str(device_id),
            "arena_extend_strategy": self.arena_extend_strategy.option_value,
            "cudnn_conv_algo_search": self.convolution_algorithm_search.option_value,
            "use_tf32": "1" if self.is_tf32_enabled else "0",
        }
        if self.memory_limit_bytes is not None:
            options["gpu_mem_limit"] = str(self.memory_limit_bytes)
        return options
