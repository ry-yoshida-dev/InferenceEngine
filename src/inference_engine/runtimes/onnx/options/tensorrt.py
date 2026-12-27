from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True, kw_only=True)
class TensorRTOptions:
    """
    Options of the ONNX Runtime TensorRT execution provider, which compiles the model into a TensorRT engine.

    Each field maps to the provider options of ONNX Runtime 1.32 named in its description. The engine is built when a
    session is opened, which can take minutes for large models, so ``engine_cache_directory`` matters most in
    production.

    Exported models take and return float32, as ``RuntimeSettings.precision`` requires; ``is_fp16_enabled`` and
    ``is_bf16_enabled`` only let TensorRT pick reduced-precision kernels inside the engine. TensorRT 11 removed these
    flags: ONNX Runtime built against it ignores them with a warning and keeps every layer in the precision of the
    model.

    Attributes
    ----------
    is_fp16_enabled : bool
        Let TensorRT run layers in float16 where faster (``trt_fp16_enable``), usually about twice as fast as float32
        on GPUs with Tensor Cores, at a small loss of accuracy.
    is_bf16_enabled : bool
        Let TensorRT run layers in bfloat16 (``trt_bf16_enable``), with the range of float32; ONNX Runtime ignores it
        with a warning on GPUs before compute capability 8.0 (Ampere).
    engine_cache_directory : str | None
        Directory built engines are saved to and loaded from (``trt_engine_cache_enable``, ``trt_engine_cache_path``);
        None builds the engine anew for every session. ONNX Runtime does not check a cached engine against changes
        of the model, the GPU or the TensorRT and ONNX Runtime versions; clear the directory after any of them.
    timing_cache_directory : str | None
        Directory of the TensorRT timing cache (``trt_timing_cache_enable``, ``trt_timing_cache_path``), the measured
        speed of every kernel tried, which shortens later builds of any model on the same GPU model; None measures
        every build anew.
    max_workspace_bytes : int | None
        Most device memory TensorRT may use as scratch space for a layer (``trt_max_workspace_size``); None keeps the
        TensorRT default, the whole device memory.
    builder_optimization_level : int
        How long TensorRT searches for fast kernels, from 0 to 5 (``trt_builder_optimization_level``): higher levels
        build longer for faster engines. 3 is the TensorRT default; levels below 3 may build much slower engines.

    Raises
    ------
    ValueError
        If a directory is blank, ``max_workspace_bytes`` is not positive or ``builder_optimization_level`` is outside
        0 to 5.
    """

    MIN_BUILDER_OPTIMIZATION_LEVEL: ClassVar[int] = 0
    MAX_BUILDER_OPTIMIZATION_LEVEL: ClassVar[int] = 5

    is_fp16_enabled: bool = False
    is_bf16_enabled: bool = False
    engine_cache_directory: str | None = None
    timing_cache_directory: str | None = None
    max_workspace_bytes: int | None = None
    builder_optimization_level: int = 3

    def __post_init__(self) -> None:
        for name, directory in (
            ("engine_cache_directory", self.engine_cache_directory),
            ("timing_cache_directory", self.timing_cache_directory),
        ):
            if directory is not None and not directory.strip():
                raise ValueError(f"{name} must not be blank; use None to disable the cache.")
        if self.max_workspace_bytes is not None and self.max_workspace_bytes <= 0:
            raise ValueError(f"max_workspace_bytes must be positive. got {self.max_workspace_bytes}")
        if self.builder_optimization_level not in range(
            self.MIN_BUILDER_OPTIMIZATION_LEVEL, self.MAX_BUILDER_OPTIMIZATION_LEVEL + 1
        ):
            raise ValueError(
                f"builder_optimization_level must be from {self.MIN_BUILDER_OPTIMIZATION_LEVEL} to "
                + f"{self.MAX_BUILDER_OPTIMIZATION_LEVEL}. got {self.builder_optimization_level}"
            )

    def provider_options(self, device_id: int) -> dict[str, str]:
        """
        Write the provider options of a TensorRT session in the string form ONNX Runtime parses.

        Booleans are written ``True`` or ``False``, the only spellings the Python binding of the TensorRT provider
        accepts; options of None fields are left out, since that binding rejects empty values.

        Parameters
        ----------
        device_id : int
            CUDA device index the engine runs on.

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
            "trt_fp16_enable": self._flag(self.is_fp16_enabled),
            "trt_bf16_enable": self._flag(self.is_bf16_enabled),
            "trt_builder_optimization_level": str(self.builder_optimization_level),
        }
        if self.max_workspace_bytes is not None:
            options["trt_max_workspace_size"] = str(self.max_workspace_bytes)
        if self.engine_cache_directory is not None:
            options["trt_engine_cache_enable"] = self._flag(True)
            options["trt_engine_cache_path"] = self.engine_cache_directory
        if self.timing_cache_directory is not None:
            options["trt_timing_cache_enable"] = self._flag(True)
            options["trt_timing_cache_path"] = self.timing_cache_directory
        return options

    @staticmethod
    def _flag(is_enabled: bool) -> str:
        return "True" if is_enabled else "False"
