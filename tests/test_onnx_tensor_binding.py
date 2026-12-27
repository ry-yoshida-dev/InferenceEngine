from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
import torch
from onnx import TensorProto, helper

from inference_engine import (
    Array,
    Device,
    ModelRuntime,
    OnnxAccelerator,
    OnnxExecutionProvider,
    OnnxModelRuntime,
    OnnxRuntimeOptions,
)

IS_CUDA_SESSION_AVAILABLE: bool = (
    torch.cuda.is_available() and OnnxExecutionProvider.CUDA in OnnxModelRuntime.available_providers()
)
IS_TENSORRT_SESSION_AVAILABLE: bool = (
    torch.cuda.is_available() and OnnxExecutionProvider.TENSORRT in OnnxModelRuntime.available_providers()
)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Model of float features and int64 ids returning the doubled features, their sign as bool, and the positions of
    the non-zero ids, whose length depends on the values.
    """
    nodes: list[onnx.NodeProto] = [
        helper.make_node("Add", ["features", "features"], ["doubled"]),
        helper.make_node("Greater", ["features", "zero"], ["is_positive"]),
        helper.make_node("NonZero", ["ids"], ["non_zero"]),
        helper.make_node("Reshape", ["non_zero", "flat"], ["positions"]),
    ]
    graph: onnx.GraphProto = helper.make_graph(
        nodes,
        "binding",
        [
            helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 3]),
            helper.make_tensor_value_info("ids", TensorProto.INT64, ["batch"]),
        ],
        [
            helper.make_tensor_value_info("doubled", TensorProto.FLOAT, ["batch", 3]),
            helper.make_tensor_value_info("is_positive", TensorProto.BOOL, ["batch", 3]),
            helper.make_tensor_value_info("positions", TensorProto.INT64, ["count"]),
        ],
        [
            helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
            helper.make_tensor("flat", TensorProto.INT64, [1], [-1]),
        ],
    )
    path: Path = tmp_path_factory.mktemp("models") / "binding.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


def cpu_model(path: Path) -> OnnxModelRuntime:
    return OnnxModelRuntime(path, Device.CPU)


def forbid_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> dict[str, Array]:
        raise AssertionError("run_tensors went through NumPy")

    monkeypatch.setattr(OnnxModelRuntime, "run", fail)
    monkeypatch.setattr(OnnxModelRuntime, "_run", fail)
    monkeypatch.setattr(ModelRuntime, "to_array", fail)


def assert_matches_run(
    model: OnnxModelRuntime, tensors: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]
) -> None:
    expected: dict[str, Array] = model.run({name: ModelRuntime.to_array(tensor) for name, tensor in tensors.items()})
    assert list(outputs) == list(model.output_names)
    for name, values in expected.items():
        np.testing.assert_array_equal(outputs[name].cpu().numpy(), values)


def test_cpu_session_binds_converted_non_contiguous_tensors_without_numpy(
    monkeypatch: pytest.MonkeyPatch, model_path: Path
) -> None:
    model: OnnxModelRuntime = cpu_model(model_path)
    assert model.tensor_device == torch.device("cpu")
    features: torch.Tensor = torch.tensor([[1.5, -2.0, 0.0, 4.0], [3.0, -1.0, 2.5, -0.5], [0.0, 1.0, -3.0, 2.0]])
    tensors: dict[str, torch.Tensor] = {
        "features": features.double().T[:, :3],
        "ids": torch.tensor([0, 7, 0, 2], dtype=torch.int32),
    }
    assert not tensors["features"].is_contiguous()
    forbid_numpy(monkeypatch)
    outputs: dict[str, torch.Tensor] = model.run_tensors(tensors)
    monkeypatch.undo()
    assert outputs["doubled"].dtype == torch.float32
    assert outputs["is_positive"].dtype == torch.bool
    assert outputs["positions"].dtype == torch.int64
    assert all(tensor.device == torch.device("cpu") for tensor in outputs.values())
    assert_matches_run(model, tensors, outputs)


def test_bfloat16_and_zero_size_inputs_are_bound(model_path: Path) -> None:
    model: OnnxModelRuntime = cpu_model(model_path)
    tensors: dict[str, torch.Tensor] = {
        "features": torch.tensor([[0.5, -1.0, 2.0], [1.0, 0.0, -4.0]], dtype=torch.bfloat16),
        "ids": torch.tensor([1, 0]),
    }
    assert_matches_run(model, tensors, model.run_tensors(tensors))
    empty: dict[str, torch.Tensor] = model.run_tensors(
        {"features": torch.zeros(0, 3), "ids": torch.zeros(0, dtype=torch.int64)}
    )
    assert empty["doubled"].shape == (0, 3)
    assert empty["positions"].shape == (0,)


def test_outputs_of_every_call_own_their_memory(model_path: Path) -> None:
    model: OnnxModelRuntime = cpu_model(model_path)
    first: dict[str, torch.Tensor] = model.run_tensors({"features": torch.ones(3, 3), "ids": torch.tensor([4, 0, 5])})
    kept: dict[str, torch.Tensor] = {name: tensor.clone() for name, tensor in first.items()}
    second: dict[str, torch.Tensor] = model.run_tensors(
        {"features": -torch.ones(5, 3), "ids": torch.tensor([0, 0, 0, 0, 9])}
    )
    assert second["positions"].tolist() == [4]
    for name, tensor in kept.items():
        assert torch.equal(first[name], tensor)
    first["doubled"].add_(1.0)
    assert torch.equal(first["doubled"], kept["doubled"] + 1.0)


def test_missing_inputs_and_onnx_runtime_without_dlpack_raise(
    monkeypatch: pytest.MonkeyPatch, model_path: Path
) -> None:
    with pytest.raises(ValueError, match=r"missing \['ids'\]"):
        cpu_model(model_path).run_tensors({"features": torch.zeros(1, 3)})
    monkeypatch.delattr(onnxruntime.OrtValue, "__dlpack__")
    model: OnnxModelRuntime = cpu_model(model_path)
    with pytest.raises(RuntimeError, match="DLPack"):
        model.run_tensors({"features": torch.zeros(1, 3), "ids": torch.zeros(1, dtype=torch.int64)})
    assert list(model.run({"features": np.zeros((1, 3)), "ids": np.zeros(1, dtype=np.int64)})) == list(
        model.output_names
    )


def run_on_cuda(model: OnnxModelRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    assert model.tensor_device == torch.device("cuda", 0)
    on_cpu: dict[str, torch.Tensor] = {
        "features": torch.tensor([[1.0, -2.0, 3.0], [-4.0, 5.0, 0.0]]),
        "ids": torch.tensor([3, 0]),
    }
    on_gpu: dict[str, torch.Tensor] = {
        "features": on_cpu["features"].double().cuda() * 1.0,
        "ids": on_cpu["ids"].cuda(),
    }
    forbid_numpy(monkeypatch)
    outputs: dict[str, torch.Tensor] = model.run_tensors(on_gpu)
    moved: dict[str, torch.Tensor] = model.run_tensors(on_cpu)
    monkeypatch.undo()
    for results in (outputs, moved):
        assert all(tensor.device == torch.device("cuda", 0) for tensor in results.values())
        assert_matches_run(model, on_cpu, results)


@pytest.mark.skipif(not IS_CUDA_SESSION_AVAILABLE, reason="needs CUDA in PyTorch and ONNX Runtime")
def test_cuda_session_keeps_tensors_on_the_gpu(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> None:
    run_on_cuda(OnnxModelRuntime(model_path, Device.CUDA), monkeypatch)


@pytest.mark.skipif(not IS_TENSORRT_SESSION_AVAILABLE, reason="needs CUDA in PyTorch and TensorRT in ONNX Runtime")
def test_tensorrt_session_keeps_tensors_on_the_gpu(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> None:
    run_on_cuda(
        OnnxModelRuntime(model_path, Device.CUDA, OnnxRuntimeOptions(accelerator=OnnxAccelerator.TENSORRT)),
        monkeypatch,
    )
