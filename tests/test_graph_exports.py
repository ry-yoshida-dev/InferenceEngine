import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from inference_engine import (
    Device,
    ExportedGraphOptions,
    ExportManifestFile,
    GraphDestination,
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
from inference_engine.graph_exports import exported_graph_options


def export_linear(path: Path) -> None:
    torch.manual_seed(0)
    OnnxExporter().export(
        torch.nn.Linear(3, 2), {"input": torch.randn(2, 3)}, ("output",), {"input": {0: "batch"}}, path
    )


def test_onnx_file_target_writes_role_files_that_the_options_open(tmp_path: Path) -> None:
    target: OnnxFileTarget = OnnxFileTarget(tmp_path / "export")
    destination: GraphDestination = target.destination("encoder")
    assert target.runtime is RuntimeKind.ONNX
    assert destination == GraphDestination(name="encoder.onnx", path=tmp_path / "export" / "encoder.onnx")
    export_linear(destination.path)
    for options in (
        ExportedGraphOptions(),
        ExportedGraphOptions(onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)),
    ):
        graph: GraphRuntime = options.open(target.runtime, Device.CPU, tmp_path / "export", destination.name)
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


def test_options_open_triton_models_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    opened: list[tuple[str, str, TritonProtocol]] = []

    class RecordingTritonGraphRuntime:
        def __init__(self, url: str, model_name: str, protocol: TritonProtocol) -> None:
            opened.append((url, model_name, protocol))

    monkeypatch.setattr(exported_graph_options, "TritonGraphRuntime", RecordingTritonGraphRuntime)
    options: ExportedGraphOptions = ExportedGraphOptions(triton_url="server:8001", triton_protocol=TritonProtocol.GRPC)
    options.open(RuntimeKind.TRITON, Device.CPU, tmp_path, "detector_text_encoder")
    assert opened == [("server:8001", "detector_text_encoder", TritonProtocol.GRPC)]


def test_options_validate_and_refuse_pytorch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="triton_url"):
        ExportedGraphOptions(triton_url="")
    with pytest.raises(ValueError, match="not PyTorch"):
        ExportedGraphOptions().open(RuntimeKind.PYTORCH, Device.CPU, tmp_path, "encoder.onnx")
    export_linear(tmp_path / "encoder.onnx")
    with pytest.raises(ValueError, match="cannot run on device cpu"):
        ExportedGraphOptions(onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CUDA)).open(
            RuntimeKind.ONNX, Device.CPU, tmp_path, "encoder.onnx"
        )


@dataclass(frozen=True, kw_only=True)
class ExampleSettings(RuntimeSettings):
    weights_path: str


def test_runtime_settings_validate_and_open_graphs_with_their_runtime(tmp_path: Path) -> None:
    export_linear(tmp_path / "encoder.onnx")
    settings: ExampleSettings = ExampleSettings(weights_path=str(tmp_path), device=Device.CPU, runtime=RuntimeKind.ONNX)
    graph: GraphRuntime = settings.open_graph(tmp_path, "encoder.onnx")
    assert isinstance(graph, OnnxGraphRuntime)
    assert graph.providers == (OnnxExecutionProvider.CPU,)
    assert settings.graph_options == ExportedGraphOptions()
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
        assert settings.graph_options.onnx_runtime == options


@dataclass(frozen=True)
class ExampleManifest:
    runtime: RuntimeKind
    precision: Precision
    encoder: str
    token_limit: int
    scale: float


def test_manifest_file_round_trips_a_dataclass_with_enums_and_numbers(tmp_path: Path) -> None:
    manifest: ExampleManifest = ExampleManifest(RuntimeKind.TRITON, Precision.FLOAT16, "clip_encoder", 77, 2.0)
    ExportManifestFile.write(tmp_path, "example.json", manifest)
    assert json.loads((tmp_path / "example.json").read_text(encoding="utf-8"))["runtime"] == "triton"
    document: ExportManifestFile = ExportManifestFile.read(tmp_path, "example.json", "example")
    assert document.path == tmp_path / "example.json"
    assert document.enum("runtime", RuntimeKind) is RuntimeKind.TRITON
    assert document.enum("precision", Precision) is Precision.FLOAT16
    assert document.string("encoder") == "clip_encoder"
    assert document.integer("token_limit") == 77
    assert document.number("scale") == 2.0
    assert document.number("token_limit") == 77.0
    assert document.has("encoder")
    assert not document.has("decoder")


def test_manifest_file_rejects_missing_files_keys_and_wrong_types(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no detector export in .*: example\.json is missing"):
        ExportManifestFile.read(tmp_path, "example.json", "detector")
    (tmp_path / "example.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        ExportManifestFile.read(tmp_path, "example.json", "detector")
    (tmp_path / "example.json").write_text(
        json.dumps({"flag": True, "name": 3, "runtime": "tensorflow"}), encoding="utf-8"
    )
    document: ExportManifestFile = ExportManifestFile.read(tmp_path, "example.json", "detector")
    with pytest.raises(KeyError, match="lacks 'missing'"):
        document.string("missing")
    with pytest.raises(TypeError, match=r"name .* must be str"):
        document.string("name")
    with pytest.raises(TypeError, match=r"flag .* must be int"):
        document.integer("flag")
    with pytest.raises(TypeError, match=r"flag .* must be float"):
        document.number("flag")
    with pytest.raises(ValueError, match="tensorflow"):
        document.enum("runtime", RuntimeKind)


def test_manifest_file_checks_the_recorded_graphs() -> None:
    ExportManifestFile.require_graphs(RuntimeKind.ONNX, {"encoder": "encoder.onnx"})
    with pytest.raises(ValueError, match="ONNX Runtime or Triton"):
        ExportManifestFile.require_graphs(RuntimeKind.PYTORCH, {"encoder": "encoder.onnx"})
    with pytest.raises(ValueError, match=r"blank: \['decoder'\]"):
        ExportManifestFile.require_graphs(RuntimeKind.TRITON, {"encoder": "clip_encoder", "decoder": " "})
