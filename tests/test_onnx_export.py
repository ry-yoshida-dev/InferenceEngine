from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import pytest
import torch
from dataclass_initializer import DataclassInitializer
from omegaconf import DictConfig, OmegaConf

import inference_engine
from inference_engine import (
    Device,
    ExportManifest,
    ModelRuntime,
    OnnxAccelerator,
    OnnxCheckpointExporter,
    OnnxCheckpointSource,
    OnnxDestination,
    OnnxExecutionProvider,
    OnnxExporter,
    OnnxExportSettings,
    OnnxExportTarget,
    OnnxFileTarget,
    OnnxModelRuntime,
    OnnxModelSource,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonModelRepository,
    TritonProtocol,
    TritonRepositoryTarget,
)
from inference_engine.runtimes.triton import model_runtime


def export_linear(path: Path) -> None:
    torch.manual_seed(0)
    OnnxExporter().export(
        torch.nn.Linear(3, 2), {"input": torch.randn(2, 3)}, ("output",), {"input": {0: "batch"}}, path
    )


def test_onnx_file_target_writes_role_files_that_settings_open(tmp_path: Path) -> None:
    target: OnnxFileTarget = OnnxFileTarget(tmp_path / "export")
    destination: OnnxDestination = target.destination("encoder")
    assert target.runtime is RuntimeKind.ONNX
    assert destination == OnnxDestination(name="encoder.onnx", path=tmp_path / "export" / "encoder.onnx")
    export_linear(destination.path)
    for options in (OnnxRuntimeOptions(), OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)):
        settings: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=target.runtime, onnx_runtime=options)
        model: ModelRuntime = settings.open_model(tmp_path / "export", destination.name)
        assert isinstance(model, OnnxModelRuntime)
        assert model.providers == (OnnxExecutionProvider.CPU,)
        assert model.run({"input": np.ones((4, 3))})["output"].shape == (4, 2)


def test_triton_repository_target_adds_prefixed_models(tmp_path: Path) -> None:
    target: TritonRepositoryTarget = TritonRepositoryTarget(
        TritonModelRepository(tmp_path), "detector", TritonModelConfig(max_batch_size=4)
    )
    destination: OnnxDestination = target.destination("text_encoder")
    assert target.runtime is RuntimeKind.TRITON
    assert destination == OnnxDestination(
        name="detector_text_encoder", path=tmp_path / "detector_text_encoder" / "1" / "model.onnx"
    )
    assert "max_batch_size: 4" in (tmp_path / "detector_text_encoder" / "config.pbtxt").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="model_name_prefix"):
        TritonRepositoryTarget(TritonModelRepository(tmp_path), " ", TritonModelConfig())


@pytest.mark.parametrize("role", ["", " ", "a/b", "..", "a\\b"])
def test_roles_must_be_names(tmp_path: Path, role: str) -> None:
    with pytest.raises(ValueError, match="role"):
        OnnxFileTarget(tmp_path).destination(role)
    with pytest.raises(ValueError, match="role"):
        TritonRepositoryTarget(TritonModelRepository(tmp_path), "model", TritonModelConfig()).destination(role)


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
    name: str = export.export("encoder", torch.nn.Linear(3, 2), {"input": torch.randn(2, 3)}, ("output",))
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
    encoder: OnnxDestination = target.destination("encoder")
    memory: OnnxDestination = target.destination("memory", is_batched=False)
    assert (encoder.name, memory.name) == ("tracker_encoder", "tracker_memory")
    assert "max_batch_size: 8" in (encoder.path.parents[1] / "config.pbtxt").read_text(encoding="utf-8")
    assert "max_batch_size: 0" in (memory.path.parents[1] / "config.pbtxt").read_text(encoding="utf-8")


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
    assert settings.target(tmp_path, str(weights)).destination("lifter").name == "best.epoch_lifter"
    assert settings.target(tmp_path, "org/model-1.5").destination("lifter").name == "model-1.5_lifter"


@dataclass(frozen=True, kw_only=True)
class LinearManifest(ExportManifest):
    MANIFEST_FILE: ClassVar[str] = "linear.json"
    EXPORT_KIND: ClassVar[str] = "linear"

    first: str
    second: str

    @override
    def recorded_models(self) -> Mapping[str, str]:
        return {"first": self.first, "second": self.second}


class LinearSource(OnnxCheckpointSource[LinearManifest]):
    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        inputs: dict[str, torch.Tensor] = {"input": torch.randn(2, 3)}
        return {
            role: OnnxModelSource(module=torch.nn.Linear(3, size), example_inputs=inputs, output_names=("output",))
            for role, size in (("first", 2), ("second", 4))
        }

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> LinearManifest:
        return LinearManifest(runtime=runtime, first=model_names["first"], second=model_names["second"])

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        (directory / "companion.txt").write_text(f"{runtime} {model_names['first']}", encoding="utf-8")


def test_a_checkpoint_is_exported_with_its_companions_and_manifest(tmp_path: Path) -> None:
    directory: Path = tmp_path / "export"
    manifest: LinearManifest = OnnxExportSettings().exporter(directory, "linear").export_checkpoint(LinearSource())
    assert manifest == LinearManifest(runtime=RuntimeKind.ONNX, first="first.onnx", second="second.onnx")
    assert LinearManifest.read(directory) == manifest
    assert (directory / "companion.txt").read_text(encoding="utf-8") == "onnx first.onnx"
    settings: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX)
    model: ModelRuntime = settings.open_model(directory, manifest.second)
    assert model.run({"input": np.ones((5, 3), dtype=np.float32)})["output"].shape == (5, 4)
    manifest.check_runtime(RuntimeKind.ONNX, directory)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        manifest.check_runtime(RuntimeKind.TRITON, directory)


@dataclass(frozen=True, kw_only=True)
class FormerManifest(ExportManifest):
    MANIFEST_FILE: ClassVar[str] = "former.json"
    EXPORT_KIND: ClassVar[str] = "former"

    encoder: str

    @override
    def recorded_graphs(self) -> Mapping[str, str]:
        return {"encoder": self.encoder}


@dataclass(frozen=True, kw_only=True)
class UnnamedManifest(ExportManifest):
    MANIFEST_FILE: ClassVar[str] = "unnamed.json"
    EXPORT_KIND: ClassVar[str] = "unnamed"


def test_former_names_still_work(tmp_path: Path) -> None:
    assert inference_engine.GraphExportSettings is OnnxExportSettings
    assert inference_engine.GraphExporter is OnnxCheckpointExporter
    assert inference_engine.GraphRuntime is ModelRuntime
    assert inference_engine.OnnxGraphRuntime is OnnxModelRuntime
    export_linear(tmp_path / "encoder.onnx")
    settings: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX)
    assert isinstance(settings.open_graph(tmp_path, "encoder.onnx"), OnnxModelRuntime)
    names: Mapping[str, str] = FormerManifest(runtime=RuntimeKind.ONNX, encoder="encoder.onnx").recorded_models()
    assert names == {"encoder": "encoder.onnx"}
    with pytest.raises(ValueError, match="blank"):
        FormerManifest(runtime=RuntimeKind.ONNX, encoder=" ")
    with pytest.raises(NotImplementedError, match="recorded_models"):
        UnnamedManifest(runtime=RuntimeKind.ONNX)
