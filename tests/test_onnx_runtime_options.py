import dataclasses
from dataclasses import dataclass
from pathlib import Path

import onnx
import pytest
from dataclass_initializer import DataclassInitializer
from omegaconf import DictConfig, OmegaConf
from onnx import TensorProto, helper

from inference_engine import (
    CoreMLComputeUnits,
    CoreMLModelFormat,
    CoreMLOptions,
    CoreMLSpecializationStrategy,
    CudaArenaExtendStrategy,
    CudaOptions,
    CudnnConvolutionAlgorithmSearch,
    Device,
    OnnxAccelerator,
    OnnxExecutionProvider,
    OnnxModelRuntime,
    OnnxRuntimeOptions,
    RuntimeKind,
    RuntimeSettings,
    TensorRTOptions,
)

EVERY_PROVIDER: frozenset[OnnxExecutionProvider] = frozenset(OnnxExecutionProvider)
IS_COREML_AVAILABLE: bool = OnnxExecutionProvider.COREML in OnnxModelRuntime.available_providers()


@dataclass(frozen=True, kw_only=True)
class ExampleSettings(RuntimeSettings):
    weights_path: str


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    graph: onnx.GraphProto = helper.make_graph(
        [helper.make_node("Add", ["features", "features"], ["doubled"])],
        "double",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 3])],
        [helper.make_tensor_value_info("doubled", TensorProto.FLOAT, ["batch", 3])],
    )
    path: Path = tmp_path_factory.mktemp("models") / "double.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


def test_default_options_map_to_the_onnx_runtime_defaults() -> None:
    assert TensorRTOptions().provider_options(0) == {
        "device_id": "0",
        "trt_fp16_enable": "False",
        "trt_bf16_enable": "False",
        "trt_builder_optimization_level": "3",
    }
    assert CudaOptions().provider_options(0) == {
        "device_id": "0",
        "arena_extend_strategy": "kNextPowerOfTwo",
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "use_tf32": "1",
    }
    assert CoreMLOptions().provider_options() == {
        "MLComputeUnits": "ALL",
        "ModelFormat": "MLProgram",
        "SpecializationStrategy": "Default",
        "AllowLowPrecisionAccumulationOnGPU": "0",
    }


def test_every_field_maps_to_its_onnx_runtime_option() -> None:
    tensorrt: TensorRTOptions = TensorRTOptions(
        is_fp16_enabled=True,
        is_bf16_enabled=True,
        engine_cache_directory="/cache/engines",
        timing_cache_directory="/cache/timing",
        max_workspace_bytes=2**31,
        builder_optimization_level=5,
    )
    assert tensorrt.provider_options(1) == {
        "device_id": "1",
        "trt_fp16_enable": "True",
        "trt_bf16_enable": "True",
        "trt_builder_optimization_level": "5",
        "trt_max_workspace_size": "2147483648",
        "trt_engine_cache_enable": "True",
        "trt_engine_cache_path": "/cache/engines",
        "trt_timing_cache_enable": "True",
        "trt_timing_cache_path": "/cache/timing",
    }
    cuda: CudaOptions = CudaOptions(
        memory_limit_bytes=4 * 2**30,
        arena_extend_strategy=CudaArenaExtendStrategy.SAME_AS_REQUESTED,
        convolution_algorithm_search=CudnnConvolutionAlgorithmSearch.HEURISTIC,
        is_tf32_enabled=False,
    )
    assert cuda.provider_options(1) == {
        "device_id": "1",
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "use_tf32": "0",
        "gpu_mem_limit": "4294967296",
    }
    coreml: CoreMLOptions = CoreMLOptions(
        compute_units=CoreMLComputeUnits.CPU_AND_NEURAL_ENGINE,
        model_format=CoreMLModelFormat.NEURAL_NETWORK,
        specialization_strategy=CoreMLSpecializationStrategy.FAST_PREDICTION,
        is_low_precision_gpu_accumulation_allowed=True,
        model_cache_directory="/cache/coreml",
    )
    assert coreml.provider_options() == {
        "MLComputeUnits": "CPUAndNeuralEngine",
        "ModelFormat": "NeuralNetwork",
        "SpecializationStrategy": "FastPrediction",
        "AllowLowPrecisionAccumulationOnGPU": "1",
        "ModelCacheDirectory": "/cache/coreml",
    }


def test_enum_values_map_to_every_onnx_runtime_spelling() -> None:
    assert [units.option_value for units in CoreMLComputeUnits] == ["ALL", "CPUAndGPU", "CPUAndNeuralEngine", "CPUOnly"]
    assert [model_format.option_value for model_format in CoreMLModelFormat] == ["MLProgram", "NeuralNetwork"]
    assert [strategy.option_value for strategy in CoreMLSpecializationStrategy] == ["Default", "FastPrediction"]
    assert [strategy.option_value for strategy in CudaArenaExtendStrategy] == ["kNextPowerOfTwo", "kSameAsRequested"]
    assert [search.option_value for search in CudnnConvolutionAlgorithmSearch] == ["EXHAUSTIVE", "HEURISTIC", "DEFAULT"]


def test_session_providers_carry_the_options_of_each_derived_provider() -> None:
    options: OnnxRuntimeOptions = OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="engines"),
        cuda=CudaOptions(is_tf32_enabled=False),
    )
    assert options.session_providers(Device.CUDA, EVERY_PROVIDER, 2) == [
        ("TensorrtExecutionProvider", options.tensorrt.provider_options(2)),
        ("CUDAExecutionProvider", options.cuda.provider_options(2)),
        ("CPUExecutionProvider", {}),
    ]
    assert options.session_providers(Device.CUDA, EVERY_PROVIDER, 2)[0][1]["trt_fp16_enable"] == "True"
    coreml: OnnxRuntimeOptions = dataclasses.replace(options, accelerator=OnnxAccelerator.AUTO)
    assert coreml.session_providers(Device.MPS, EVERY_PROVIDER, 0) == [
        ("CoreMLExecutionProvider", CoreMLOptions().provider_options()),
        ("CPUExecutionProvider", {}),
    ]
    assert coreml.session_providers(Device.CPU, EVERY_PROVIDER, 0) == [("CPUExecutionProvider", {})]


def test_options_validate_their_values() -> None:
    with pytest.raises(ValueError, match="engine_cache_directory"):
        TensorRTOptions(engine_cache_directory=" ")
    with pytest.raises(ValueError, match="timing_cache_directory"):
        TensorRTOptions(timing_cache_directory="")
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        TensorRTOptions(max_workspace_bytes=0)
    for level in (-1, 6):
        with pytest.raises(ValueError, match="builder_optimization_level"):
            TensorRTOptions(builder_optimization_level=level)
    with pytest.raises(ValueError, match="memory_limit_bytes"):
        CudaOptions(memory_limit_bytes=-1)
    with pytest.raises(ValueError, match="model_cache_directory"):
        CoreMLOptions(model_cache_directory=" ")
    for size in (0, -1):
        with pytest.raises(ValueError, match="fixed_batch_size"):
            CoreMLOptions(fixed_batch_size=size)
    for provider_options in (TensorRTOptions().provider_options, CudaOptions().provider_options):
        with pytest.raises(ValueError, match="device_id"):
            provider_options(-1)


SETTINGS_YAML: str = """
example:
  weights_path: model
  device: cuda
  runtime: onnx
  onnx_runtime:
    accelerator: tensorrt
    tensorrt:
      is_fp16_enabled: true
      is_bf16_enabled: false
      engine_cache_directory: /cache/engines
      timing_cache_directory: null
      max_workspace_bytes: 1073741824
      builder_optimization_level: 4
    cuda:
      memory_limit_bytes: null
      arena_extend_strategy: same_as_requested
      convolution_algorithm_search: heuristic
      is_tf32_enabled: false
    coreml:
      compute_units: cpu_and_gpu
      model_format: neural_network
      specialization_strategy: fast_prediction
      is_low_precision_gpu_accumulation_allowed: true
      model_cache_directory: /cache/coreml
      fixed_batch_size: 16
"""


def config_of(document: str, overrides: tuple[str, ...] = ()) -> DictConfig:
    config: object = OmegaConf.create(document)
    assert isinstance(config, DictConfig)
    # Hydra configs are in struct mode, where overrides may only set keys the YAML already has.
    OmegaConf.set_struct(config, True)
    merged: object = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    assert isinstance(merged, DictConfig)
    return merged


def build_example(config: DictConfig) -> ExampleSettings:
    section: object = config.example
    assert isinstance(section, DictConfig)
    return DataclassInitializer.build(ExampleSettings, section)


def test_settings_build_from_yaml_with_dataclass_initializer() -> None:
    settings: ExampleSettings = build_example(config_of(SETTINGS_YAML))
    assert settings.onnx_runtime == OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(
            is_fp16_enabled=True,
            engine_cache_directory="/cache/engines",
            max_workspace_bytes=2**30,
            builder_optimization_level=4,
        ),
        cuda=CudaOptions(
            arena_extend_strategy=CudaArenaExtendStrategy.SAME_AS_REQUESTED,
            convolution_algorithm_search=CudnnConvolutionAlgorithmSearch.HEURISTIC,
            is_tf32_enabled=False,
        ),
        coreml=CoreMLOptions(
            compute_units=CoreMLComputeUnits.CPU_AND_GPU,
            model_format=CoreMLModelFormat.NEURAL_NETWORK,
            specialization_strategy=CoreMLSpecializationStrategy.FAST_PREDICTION,
            is_low_precision_gpu_accumulation_allowed=True,
            model_cache_directory="/cache/coreml",
            fixed_batch_size=16,
        ),
    )
    assert settings.runtime is RuntimeKind.ONNX


def test_command_line_overrides_reach_the_provider_options() -> None:
    settings: ExampleSettings = build_example(
        config_of(
            SETTINGS_YAML,
            ("example.onnx_runtime.accelerator=cuda", "example.onnx_runtime.cuda.memory_limit_bytes=2147483648"),
        )
    )
    assert settings.onnx_runtime.accelerator is OnnxAccelerator.CUDA
    assert settings.onnx_runtime.cuda.memory_limit_bytes == 2**31


def test_omitted_sections_take_their_defaults() -> None:
    settings: ExampleSettings = build_example(
        config_of("example:\n  weights_path: model\n  onnx_runtime:\n    accelerator: cpu\n")
    )
    assert settings.onnx_runtime == OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
    assert build_example(config_of("example:\n  weights_path: model\n")).onnx_runtime == OnnxRuntimeOptions()


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ("example.onnx_runtime.tensorrt.max_workspace_bytes=1.5", ValueError),
        ("example.onnx_runtime.tensorrt.is_fp16_enabled=1", TypeError),
        ("example.onnx_runtime.accelerator=npu", ValueError),
        ("example.onnx_runtime.tensorrt.builder_optimization_level=9", ValueError),
        ("example.device=cpu", ValueError),
    ],
)
def test_dataclass_initializer_rejects_invalid_values(override: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        build_example(config_of(SETTINGS_YAML, (override,)))


def test_unknown_provider_options_are_rejected() -> None:
    config: DictConfig = config_of(SETTINGS_YAML)
    OmegaConf.set_struct(config, False)
    config.example.onnx_runtime.tensorrt.trt_dla_enable = True
    with pytest.raises(ValueError, match="Unexpected keys"):
        build_example(config)


def test_cpu_session_runs_with_the_derived_chain(model_path: Path) -> None:
    model: OnnxModelRuntime = OnnxModelRuntime(model_path, Device.CPU)
    assert model.providers == (OnnxExecutionProvider.CPU,)
    assert set(model.provider_options) == {OnnxExecutionProvider.CPU}


@pytest.mark.skipif(not IS_COREML_AVAILABLE, reason="needs the Core ML provider of ONNX Runtime")
def test_coreml_session_applies_the_options(model_path: Path, tmp_path: Path) -> None:
    options: OnnxRuntimeOptions = OnnxRuntimeOptions(
        coreml=CoreMLOptions(compute_units=CoreMLComputeUnits.CPU_ONLY, model_cache_directory=str(tmp_path))
    )
    model: OnnxModelRuntime = OnnxModelRuntime(model_path, Device.MPS, options)
    assert model.providers == (OnnxExecutionProvider.COREML, OnnxExecutionProvider.CPU)
    applied: dict[str, str] = model.provider_options[OnnxExecutionProvider.COREML]
    assert {name: applied[name] for name in options.coreml.provider_options()} == options.coreml.provider_options()


def test_providers_onnx_runtime_fails_to_create_raise(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> None:
    claimed: frozenset[OnnxExecutionProvider] = OnnxModelRuntime.available_providers() | {OnnxExecutionProvider.CUDA}
    if OnnxExecutionProvider.CUDA in OnnxModelRuntime.available_providers():
        pytest.skip("CUDA is really available")
    monkeypatch.setattr(OnnxModelRuntime, "available_providers", staticmethod(lambda: claimed))
    with (
        pytest.warns(UserWarning, match="not in available provider names"),
        pytest.raises(RuntimeError, match=r"could not create the providers \['CUDAExecutionProvider'\]"),
    ):
        OnnxModelRuntime(model_path, Device.CUDA)
