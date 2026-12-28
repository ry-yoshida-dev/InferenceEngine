from dataclasses import dataclass

from .compute_units import CoreMLComputeUnits
from .model_format import CoreMLModelFormat
from .specialization_strategy import CoreMLSpecializationStrategy


@dataclass(frozen=True, kw_only=True)
class CoreMLOptions:
    """
    Options of the ONNX Runtime Core ML execution provider, which converts the model into a Core ML model.

    Each field but ``fixed_batch_size`` maps to the provider option of ONNX Runtime 1.32 named in its description. The
    defaults are those of ONNX Runtime except ``model_format``: the ML Program format runs more operators on the GPU
    and Neural Engine.

    Attributes
    ----------
    compute_units : CoreMLComputeUnits
        Hardware Core ML may run on (``MLComputeUnits``).
    model_format : CoreMLModelFormat
        Core ML model format the model is converted into (``ModelFormat``).
    specialization_strategy : CoreMLSpecializationStrategy
        How Core ML specializes the model when it loads (``SpecializationStrategy``).
    is_low_precision_gpu_accumulation_allowed : bool
        Let the GPU accumulate in float16 instead of float32 (``AllowLowPrecisionAccumulationOnGPU``): faster, less
        accurate.
    model_cache_directory : str | None
        Directory the converted Core ML models are kept in across sessions (``ModelCacheDirectory``), saving the
        conversion and compilation on later loads; None converts in a temporary directory for every session. The
        cache is keyed by the ``COREML_CACHE_KEY`` metadata of the model, which ``OnnxExporter`` renews with every
        export, or else by its path. Models of other tools without that metadata would keep running from the cache
        after a change: clear it whenever such a file is replaced.
    fixed_batch_size : int | None
        Rows of every model call: more rows are divided among several calls, and missing ones are filled up with zeros
        and dropped from the outputs. Core ML prepares anew whenever the shape of its input changes, so this is much
        faster where the number of rows changes from call to call, such as persons per frame, but computes a full
        batch even for one row. Only for models whose outputs have one row per input row, computed from that row
        alone. None runs the rows as they come. Not an option of ONNX Runtime.

    Raises
    ------
    ValueError
        If ``model_cache_directory`` is blank or ``fixed_batch_size`` is not positive.
    """

    compute_units: CoreMLComputeUnits = CoreMLComputeUnits.ALL
    model_format: CoreMLModelFormat = CoreMLModelFormat.ML_PROGRAM
    specialization_strategy: CoreMLSpecializationStrategy = CoreMLSpecializationStrategy.DEFAULT
    is_low_precision_gpu_accumulation_allowed: bool = False
    model_cache_directory: str | None = None
    fixed_batch_size: int | None = None

    def __post_init__(self) -> None:
        if self.model_cache_directory is not None and not self.model_cache_directory.strip():
            raise ValueError("model_cache_directory must not be blank; use None for no cache.")
        if self.fixed_batch_size is not None and self.fixed_batch_size <= 0:
            raise ValueError(f"fixed_batch_size must be positive. got {self.fixed_batch_size}")

    def provider_options(self) -> dict[str, str]:
        """
        Write the provider options of a Core ML session in the string form ONNX Runtime parses.

        Booleans are written ``1`` or ``0``, since the provider reads any other value as false; the option of a None
        field is left out.

        Returns
        -------
        dict[str, str]
            Options keyed by ONNX Runtime option name.
        """
        options: dict[str, str] = {
            "MLComputeUnits": self.compute_units.option_value,
            "ModelFormat": self.model_format.option_value,
            "SpecializationStrategy": self.specialization_strategy.option_value,
            "AllowLowPrecisionAccumulationOnGPU": "1" if self.is_low_precision_gpu_accumulation_allowed else "0",
        }
        if self.model_cache_directory is not None:
            options["ModelCacheDirectory"] = self.model_cache_directory
        return options
