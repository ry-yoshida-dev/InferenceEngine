from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import pytest
import torch
from dataclass_initializer import DataclassInitializer
from omegaconf import DictConfig, OmegaConf

from inference_engine import (
    Array,
    CoreMLOptions,
    Device,
    ExportedModels,
    ModelRuntime,
    OnnxAccelerator,
    OnnxCheckpointExporter,
    OnnxCheckpointSource,
    OnnxExecutionProvider,
    OnnxExporter,
    OnnxExportSettings,
    OnnxExportTarget,
    OnnxModelRuntime,
    OnnxModelSource,
    OnnxRuntimeOptions,
    OnnxRuntimeTarget,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonModelRepository,
    TritonProtocol,
    TritonTarget,
)
from inference_engine.runtimes.triton import model_runtime


def export_linear(path: Path) -> None:
    torch.manual_seed(0)
    OnnxExporter().export(
        torch.nn.Linear(3, 2), {"input": torch.randn(2, 3)}, ("output",), {"input": {0: "batch"}}, path
    )


def test_onnx_runtime_target_writes_role_files_that_settings_open(tmp_path: Path) -> None:
    target: OnnxRuntimeTarget = OnnxRuntimeTarget(tmp_path / "export")
    path: Path = target.prepare_path("encoder")
    assert target.runtime is RuntimeKind.ONNX
    assert path == tmp_path / "export" / "encoder.onnx"
    export_linear(path)
    for options in (OnnxRuntimeOptions(), OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)):
        settings: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=target.runtime, onnx_runtime=options)
        model: ModelRuntime = settings.open_model(tmp_path / "export", target.model_name("encoder"))
        assert isinstance(model, OnnxModelRuntime)
        assert model.providers == (OnnxExecutionProvider.CPU,)
        assert model.run({"input": np.ones((4, 3))})["output"].shape == (4, 2)


def test_triton_target_adds_prefixed_models(tmp_path: Path) -> None:
    target: TritonTarget = TritonTarget(
        TritonModelRepository(tmp_path), "detector", TritonModelConfig(max_batch_size=4)
    )
    assert target.runtime is RuntimeKind.TRITON
    assert target.model_name("text_encoder") == "detector_text_encoder"
    assert target.prepare_path("text_encoder") == tmp_path / "detector_text_encoder" / "1" / "model.onnx"
    assert "max_batch_size: 4" in (tmp_path / "detector_text_encoder" / "config.pbtxt").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="model_name_prefix"):
        TritonTarget(TritonModelRepository(tmp_path), " ", TritonModelConfig())


@pytest.mark.parametrize("role", ["", " ", "a/b", "..", "a\\b"])
def test_roles_must_be_names(tmp_path: Path, role: str) -> None:
    with pytest.raises(ValueError, match="role"):
        OnnxRuntimeTarget(tmp_path).prepare_path(role)
    with pytest.raises(ValueError, match="role"):
        TritonTarget(TritonModelRepository(tmp_path), "model", TritonModelConfig()).prepare_path(role)


def test_settings_open_triton_models_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    opened: list[tuple[str, str, TritonProtocol]] = []

    class RecordingTritonModelRuntime:
        def __init__(self, url: str, model_name: str, protocol: TritonProtocol) -> None:
            opened.append((url, model_name, protocol))

    monkeypatch.setattr(model_runtime, "TritonModelRuntime", RecordingTritonModelRuntime)
    settings: RuntimeSettings = RuntimeSettings(
        runtime=RuntimeKind.TRITON, triton_url="server:8001", triton_protocol=TritonProtocol.GRPC
    )
    settings.open_model(tmp_path, "detector_text_encoder")
    assert opened == [("server:8001", "detector_text_encoder", TritonProtocol.GRPC)]


@dataclass(frozen=True, kw_only=True)
class ExampleSettings(RuntimeSettings):
    weights_path: str


def test_runtime_settings_validate_and_open_models_with_their_runtime(tmp_path: Path) -> None:
    export_linear(tmp_path / "encoder.onnx")
    settings: ExampleSettings = ExampleSettings(weights_path=str(tmp_path), device=Device.CPU, runtime=RuntimeKind.ONNX)
    model: ModelRuntime = settings.open_model(tmp_path, "encoder.onnx")
    assert isinstance(model, OnnxModelRuntime)
    assert model.providers == (OnnxExecutionProvider.CPU,)
    for runtime in (RuntimeKind.ONNX, RuntimeKind.TRITON):
        with pytest.raises(ValueError, match=r"tensorrt\.is_fp16_enabled"):
            ExampleSettings(weights_path="model", runtime=runtime, precision=Precision.FLOAT16)
    with pytest.raises(ValueError, match="triton_url"):
        ExampleSettings(weights_path="model", triton_url=" ")
    with pytest.raises(ValueError, match="not PyTorch"):
        ExampleSettings(weights_path="model").open_model(tmp_path, "encoder.onnx")
    assert ExampleSettings(weights_path="model", precision=Precision.FLOAT16).runtime is RuntimeKind.PYTORCH


@pytest.mark.parametrize(
    ("device", "accelerator"),
    [
        (Device.CPU, OnnxAccelerator.TENSORRT),
        (Device.MPS, OnnxAccelerator.TENSORRT),
        (Device.CPU, OnnxAccelerator.CUDA),
        (Device.CUDA, OnnxAccelerator.COREML),
        (Device.CUDA, OnnxAccelerator.CPU),
    ],
)
def test_runtime_settings_refuse_an_accelerator_of_another_device(device: Device, accelerator: OnnxAccelerator) -> None:
    options: OnnxRuntimeOptions = OnnxRuntimeOptions(accelerator=accelerator)
    with pytest.raises(ValueError, match=f"accelerator {accelerator} cannot run on device {device}"):
        ExampleSettings(weights_path="model", device=device, runtime=RuntimeKind.ONNX, onnx_runtime=options)
    for runtime in (RuntimeKind.PYTORCH, RuntimeKind.TRITON):
        settings: ExampleSettings = ExampleSettings(
            weights_path="model", device=device, runtime=runtime, onnx_runtime=options
        )
        assert settings.onnx_runtime == options


@pytest.mark.parametrize("runtime", [RuntimeKind.ONNX, RuntimeKind.TRITON])
def test_an_exporter_names_the_models_of_its_runtime(tmp_path: Path, runtime: RuntimeKind) -> None:
    export: OnnxCheckpointExporter = OnnxExportSettings(runtime=runtime).exporter(
        tmp_path / "export", "publisher/linear"
    )
    source: OnnxModelSource = OnnxModelSource(
        module=torch.nn.Linear(3, 2), example_inputs={"input": torch.randn(2, 3)}, output_names=("output",)
    )
    name: str = export.export_model("encoder", source)
    assert export.runtime is runtime
    if runtime is RuntimeKind.TRITON:
        assert name == "linear_encoder"
        assert (tmp_path / "export" / "model_repository" / name / "1" / "model.onnx").is_file()
        return
    model: ModelRuntime = RuntimeSettings(device=Device.CPU, runtime=runtime).open_model(tmp_path / "export", name)
    assert model.run({"input": np.ones((5, 3), dtype=np.float32)})["output"].shape == (5, 2)


def test_triton_joins_requests_of_batched_models_only(tmp_path: Path) -> None:
    settings: OnnxExportSettings = OnnxExportSettings(
        runtime=RuntimeKind.TRITON,
        triton_model_name_prefix="tracker",
        triton_model=TritonModelConfig(max_batch_size=8),
    )
    target: OnnxExportTarget = settings.target(tmp_path, "weights")
    encoder: Path = target.prepare_path("encoder")
    memory: Path = target.prepare_path("memory", is_batched=False)
    assert (target.model_name("encoder"), target.model_name("memory")) == ("tracker_encoder", "tracker_memory")
    assert "max_batch_size: 8" in (encoder.parents[1] / "config.pbtxt").read_text(encoding="utf-8")
    assert "max_batch_size: 0" in (memory.parents[1] / "config.pbtxt").read_text(encoding="utf-8")


def test_only_checkpoints_are_exported_and_only_for_exported_runtimes() -> None:
    RuntimeSettings().check_exportable()
    with pytest.raises(ValueError, match="from a checkpoint"):
        RuntimeSettings(runtime=RuntimeKind.TRITON).check_exportable()


def test_refuses_a_batch_size_that_is_not_positive() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        RuntimeSettings(batch_size=0)
    with pytest.raises(ValueError, match="ONNX Runtime or Triton"):
        OnnxExportSettings(runtime=RuntimeKind.PYTORCH)
    with pytest.raises(ValueError, match="triton_model_name_prefix"):
        OnnxExportSettings(triton_model_name_prefix=" ")


def test_export_settings_build_from_a_configuration() -> None:
    section: DictConfig = OmegaConf.create({"runtime": "triton", "triton_model": {"max_batch_size": 4}})
    settings: OnnxExportSettings = DataclassInitializer.build(OnnxExportSettings, section)
    assert settings.triton_model == TritonModelConfig(max_batch_size=4)


def test_default_triton_names_drop_the_suffix_of_local_files_only(tmp_path: Path) -> None:
    weights: Path = tmp_path / "best.epoch.pth"
    weights.touch()
    settings: OnnxExportSettings = OnnxExportSettings(runtime=RuntimeKind.TRITON)
    assert settings.target(tmp_path, str(weights)).model_name("lifter") == "best.epoch_lifter"
    assert settings.target(tmp_path, "org/model-1.5").model_name("lifter") == "model-1.5_lifter"


@dataclass(frozen=True, kw_only=True)
class ExportedLinearModels(ExportedModels):
    FILE_NAME: ClassVar[str] = "linear.json"
    EXPORT_KIND: ClassVar[str] = "linear"

    first: str
    second: str

    @override
    def recorded_models(self) -> Mapping[str, str]:
        return {"first": self.first, "second": self.second}


class LinearSource(OnnxCheckpointSource[ExportedLinearModels]):
    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        inputs: dict[str, torch.Tensor] = {"input": torch.randn(2, 3)}
        return {
            role: OnnxModelSource(module=torch.nn.Linear(3, size), example_inputs=inputs, output_names=("output",))
            for role, size in (("first", 2), ("second", 4))
        }

    @override
    def exported_models(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ExportedLinearModels:
        return ExportedLinearModels(runtime=runtime, first=model_names["first"], second=model_names["second"])

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        (directory / "companion.txt").write_text(f"{runtime} {model_names['first']}", encoding="utf-8")


def test_a_checkpoint_is_exported_with_its_companions_and_record(tmp_path: Path) -> None:
    directory: Path = tmp_path / "export"
    exported_models: ExportedLinearModels = (
        OnnxExportSettings().exporter(directory, "linear").export_checkpoint(LinearSource())
    )
    assert exported_models == ExportedLinearModels(runtime=RuntimeKind.ONNX, first="first.onnx", second="second.onnx")
    assert ExportedLinearModels.read(directory) == exported_models
    assert (directory / "companion.txt").read_text(encoding="utf-8") == "onnx first.onnx"
    settings: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX)
    model: ModelRuntime = settings.open_model(directory, exported_models.second)
    assert model.run({"input": np.ones((5, 3), dtype=np.float32)})["output"].shape == (5, 4)
    exported_models.check_runtime(RuntimeKind.ONNX, directory)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        exported_models.check_runtime(RuntimeKind.TRITON, directory)


@dataclass(frozen=True, kw_only=True)
class ExportedUnnamedModels(ExportedModels):
    FILE_NAME: ClassVar[str] = "unnamed.json"
    EXPORT_KIND: ClassVar[str] = "unnamed"


def test_a_record_must_name_its_models() -> None:
    with pytest.raises(NotImplementedError, match="recorded_models"):
        ExportedUnnamedModels(runtime=RuntimeKind.ONNX)


class FailingSource(LinearSource):
    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        models: dict[str, OnnxModelSource] = dict(super().models())
        return {**models, "second": replace(models["second"], output_names=("output", "missing"))}


def test_an_export_that_fails_leaves_no_record_of_the_models_it_replaced(tmp_path: Path) -> None:
    OnnxExportSettings().exporter(tmp_path, "linear").export_checkpoint(LinearSource())
    with pytest.raises(ValueError, match="one per output name"):
        OnnxExportSettings().exporter(tmp_path, "linear").export_checkpoint(FailingSource())
    with pytest.raises(FileNotFoundError, match="no linear export"):
        ExportedLinearModels.read(tmp_path)


class ConstantScale(torch.nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale: torch.nn.Parameter = torch.nn.Parameter(torch.full((3, 2), scale))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.scale


@pytest.mark.skipif(
    OnnxExecutionProvider.COREML not in OnnxModelRuntime.available_providers(),
    reason="needs the Core ML provider of ONNX Runtime",
)
@pytest.mark.parametrize("fixed_batch_size", [None, 4])
def test_an_export_to_the_same_path_is_not_run_from_the_core_ml_cache(
    tmp_path: Path, fixed_batch_size: int | None
) -> None:
    path: Path = tmp_path / "scale.onnx"
    cache: Path = tmp_path / "cache"
    cache.mkdir()
    options: OnnxRuntimeOptions = OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.COREML,
        coreml=CoreMLOptions(model_cache_directory=str(cache), fixed_batch_size=fixed_batch_size),
    )
    for scale in (1.0, 2.0):
        OnnxExporter().export(
            ConstantScale(scale), {"features": torch.rand(2, 3)}, ("scaled",), {"features": {0: "batch"}}, path
        )
        for _ in range(2):
            model: OnnxModelRuntime = OnnxModelRuntime(path, Device.AUTO, options)
            scaled: Array = model.run({"features": np.ones((2, 3))})["scaled"]
            assert scaled.tolist() == np.full((2, 2), 3 * scale).tolist()
