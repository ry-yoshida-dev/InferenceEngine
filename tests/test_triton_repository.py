from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from inference_engine import (
    OnnxExporter,
    Precision,
    TritonInstanceKind,
    TritonModelConfig,
    TritonModelRepository,
)


def parse(text: str) -> dict[str, object]:
    """Read a ``config.pbtxt`` with the protobuf definition of Triton; fields at their default value are left out."""
    model_config_pb2 = pytest.importorskip("tritonclient.grpc.model_config_pb2")
    from google.protobuf import json_format, text_format
    from google.protobuf.message import Message

    message: Message = text_format.Parse(text, model_config_pb2.ModelConfig())
    values: dict[str, object] = json_format.MessageToDict(message, preserving_proto_field_name=True)
    return values


def test_add_model_lays_out_the_config_and_the_model_with_its_weights(tmp_path: Path) -> None:
    repository: TritonModelRepository = TritonModelRepository(tmp_path / "models")
    path: Path = repository.add_model("projection", TritonModelConfig(), version=2)
    assert path == tmp_path / "models" / "projection" / "2" / "model.onnx"
    OnnxExporter().export(
        torch.nn.Linear(3, 4), {"input": torch.randn(2, 3)}, ("output",), {"input": {0: "batch"}}, path
    )
    assert sorted(file.name for file in path.parent.iterdir()) == ["model.onnx", "model.onnx.data"]
    assert parse((tmp_path / "models" / "projection" / "config.pbtxt").read_text(encoding="utf-8")) == {
        "name": "projection",
        "backend": "onnxruntime",
        "instance_group": [{"count": 1}],
    }


def test_config_renders_batching_instances_and_tensorrt() -> None:
    config: TritonModelConfig = TritonModelConfig(
        max_batch_size=16,
        instance_kind=TritonInstanceKind.GPU,
        instance_count=2,
        tensorrt_precision=Precision.FLOAT16,
    )
    assert parse(config.render("encoder")) == {
        "name": "encoder",
        "backend": "onnxruntime",
        "max_batch_size": 16,
        "instance_group": [{"kind": "KIND_GPU", "count": 2}],
        "dynamic_batching": {},
        "optimization": {
            "execution_accelerators": {
                "gpu_execution_accelerator": [{"name": "tensorrt", "parameters": {"precision_mode": "FP16"}}]
            }
        },
    }


@pytest.mark.parametrize(
    ("create", "message"),
    [
        (lambda: TritonModelConfig(max_batch_size=-1), "max_batch_size"),
        (lambda: TritonModelConfig(instance_count=0), "instance_count"),
        (lambda: TritonModelConfig(tensorrt_precision=Precision.BFLOAT16), "float16"),
        (
            lambda: TritonModelConfig(tensorrt_precision=Precision.FLOAT32, instance_kind=TritonInstanceKind.CPU),
            "GPU",
        ),
    ],
)
def test_invalid_configs_raise(create: Callable[[], TritonModelConfig], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        create()


@pytest.mark.parametrize("model_name", ["", " ", "a/b", "..", 'a"b', "a\\b", "a\nb"])
def test_invalid_model_names_raise(tmp_path: Path, model_name: str) -> None:
    with pytest.raises(ValueError, match="model_name"):
        TritonModelRepository(tmp_path).add_model(model_name, TritonModelConfig())


def test_versions_start_at_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="version"):
        TritonModelRepository(tmp_path).add_model("encoder", TritonModelConfig(), version=0)
