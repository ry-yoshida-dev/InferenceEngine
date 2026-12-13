from pathlib import Path

import numpy as np
import pytest
import torch

from inference_engine import (
    Device,
    ExportedGraphOptions,
    GraphDestination,
    GraphRuntime,
    OnnxExecutionProvider,
    OnnxExporter,
    OnnxFileTarget,
    OnnxGraphRuntime,
    RuntimeKind,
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
    for options in (ExportedGraphOptions(), ExportedGraphOptions(onnx_providers=(OnnxExecutionProvider.CPU,))):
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
    with pytest.raises(ValueError, match="repeat"):
        ExportedGraphOptions(onnx_providers=(OnnxExecutionProvider.CPU, OnnxExecutionProvider.CPU))
    with pytest.raises(ValueError, match="triton_url"):
        ExportedGraphOptions(triton_url="")
    with pytest.raises(ValueError, match="not PyTorch"):
        ExportedGraphOptions().open(RuntimeKind.PYTORCH, Device.CPU, tmp_path, "encoder.onnx")
