from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from dataclass_initializer import DataclassInitializer
from omegaconf import DictConfig, OmegaConf

from inference_engine import (
    Device,
    GraphDestination,
    GraphExporter,
    GraphExportSettings,
    GraphExportTarget,
    GraphRuntime,
    OnnxAccelerator,
    OnnxExecutionProvider,
    OnnxExporter,
    OnnxFileTarget,
    OnnxGraphRuntime,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonModelRepository,
    TritonProtocol,
    TritonRepositoryTarget,
)
from inference_engine.runtimes.triton import graph_runtime


def export_linear(path: Path) -> None:
    torch.manual_seed(0)
    OnnxExporter().export(
        torch.nn.Linear(3, 2), {"input": torch.randn(2, 3)}, ("output",), {"input": {0: "batch"}}, path
    )


def test_onnx_file_target_writes_role_files_that_settings_open(tmp_path: Path) -> None:
    target: OnnxFileTarget = OnnxFileTarget(tmp_path / "export")
    destination: GraphDestination = target.destination("encoder")
    assert target.runtime is RuntimeKind.ONNX
    assert destination == GraphDestination(name="encoder.onnx", path=tmp_path / "export" / "encoder.onnx")
    export_linear(destination.path)
    for options in (OnnxRuntimeOptions(), OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)):
        settings: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=target.runtime, onnx_runtime=options)
        graph: GraphRuntime = settings.open_graph(tmp_path / "export", destination.name)
        assert isinstance(graph, OnnxGraphRuntime)
        assert graph.providers == (OnnxExecutionProvider.CPU,)
        assert graph.run({"input": np.ones((4, 3))})["output"].shape == (4, 2)


def test_triton_repository_target_adds_prefixed_models(tmp_path: Path) -> None:
    target: TritonRepositoryTarget = TritonRepositoryTarget(
        TritonModelRepository(tmp_path), "detector", TritonModelConfig(max_batch_size=4)
    )
    destination: GraphDestination = target.destination("text_encoder")
    assert target.runtime is RuntimeKind.TRITON
    assert destination == GraphDestination(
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

    class RecordingTritonGraphRuntime:
        def __init__(self, url: str, model_name: str, protocol: TritonProtocol) -> None:
            opened.append((url, model_name, protocol))

    monkeypatch.setattr(graph_runtime, "TritonGraphRuntime", RecordingTritonGraphRuntime)
    settings: RuntimeSettings = RuntimeSettings(
        runtime=RuntimeKind.TRITON, triton_url="server:8001", triton_protocol=TritonProtocol.GRPC
    )
    settings.open_graph(tmp_path, "detector_text_encoder")
    assert opened == [("server:8001", "detector_text_encoder", TritonProtocol.GRPC)]


@dataclass(frozen=True, kw_only=True)
class ExampleSettings(RuntimeSettings):
    weights_path: str


def test_runtime_settings_validate_and_open_graphs_with_their_runtime(tmp_path: Path) -> None:
    export_linear(tmp_path / "encoder.onnx")
    settings: ExampleSettings = ExampleSettings(weights_path=str(tmp_path), device=Device.CPU, runtime=RuntimeKind.ONNX)
    graph: GraphRuntime = settings.open_graph(tmp_path, "encoder.onnx")
    assert isinstance(graph, OnnxGraphRuntime)
    assert graph.providers == (OnnxExecutionProvider.CPU,)
    for runtime in (RuntimeKind.ONNX, RuntimeKind.TRITON):
        with pytest.raises(ValueError, match=r"tensorrt\.is_fp16_enabled"):
            ExampleSettings(weights_path="model", runtime=runtime, precision=Precision.FLOAT16)
    with pytest.raises(ValueError, match="triton_url"):
        ExampleSettings(weights_path="model", triton_url=" ")
    with pytest.raises(ValueError, match="not PyTorch"):
        ExampleSettings(weights_path="model").open_graph(tmp_path, "encoder.onnx")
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
def test_an_exporter_names_the_graphs_of_its_runtime(tmp_path: Path, runtime: RuntimeKind) -> None:
    export: GraphExporter = GraphExportSettings(runtime=runtime).exporter(tmp_path / "export", "publisher/linear")
    name: str = export.export("encoder", torch.nn.Linear(3, 2), {"input": torch.randn(2, 3)}, ("output",))
    assert export.runtime is runtime
    if runtime is RuntimeKind.TRITON:
        assert name == "linear_encoder"
        assert (tmp_path / "export" / "model_repository" / name / "1" / "model.onnx").is_file()
        return
    graph: GraphRuntime = RuntimeSettings(device=Device.CPU, runtime=runtime).open_graph(tmp_path / "export", name)
    assert graph.run({"input": np.ones((5, 3), dtype=np.float32)})["output"].shape == (5, 2)


def test_triton_joins_requests_of_batched_graphs_only(tmp_path: Path) -> None:
    settings: GraphExportSettings = GraphExportSettings(
        runtime=RuntimeKind.TRITON,
        triton_model_name_prefix="tracker",
        triton_model=TritonModelConfig(max_batch_size=8),
    )
    target: GraphExportTarget = settings.target(tmp_path, "weights")
    encoder: GraphDestination = target.destination("encoder")
    memory: GraphDestination = target.destination("memory", is_batched=False)
    assert (encoder.name, memory.name) == ("tracker_encoder", "tracker_memory")
    assert "max_batch_size: 8" in (encoder.path.parents[1] / "config.pbtxt").read_text(encoding="utf-8")
    assert "max_batch_size: 0" in (memory.path.parents[1] / "config.pbtxt").read_text(encoding="utf-8")


def test_only_checkpoints_are_exported_and_only_for_exported_runtimes() -> None:
    RuntimeSettings().check_exportable()
    with pytest.raises(ValueError, match="from a checkpoint"):
        RuntimeSettings(runtime=RuntimeKind.TRITON).check_exportable()
    with pytest.raises(ValueError, match="ONNX Runtime or Triton"):
        GraphExportSettings(runtime=RuntimeKind.PYTORCH)
    with pytest.raises(ValueError, match="triton_model_name_prefix"):
        GraphExportSettings(triton_model_name_prefix=" ")


def test_export_settings_build_from_a_configuration() -> None:
    section: DictConfig = OmegaConf.create({"runtime": "triton", "triton_model": {"max_batch_size": 4}})
    settings: GraphExportSettings = DataclassInitializer.build(GraphExportSettings, section)
    assert settings.triton_model == TritonModelConfig(max_batch_size=4)


def test_default_triton_names_drop_the_suffix_of_local_files_only(tmp_path: Path) -> None:
    weights: Path = tmp_path / "best.epoch.pth"
    weights.touch()
    settings: GraphExportSettings = GraphExportSettings(runtime=RuntimeKind.TRITON)
    assert settings.target(tmp_path, str(weights)).destination("lifter").name == "best.epoch_lifter"
    assert settings.target(tmp_path, "org/model-1.5").destination("lifter").name == "model-1.5_lifter"
