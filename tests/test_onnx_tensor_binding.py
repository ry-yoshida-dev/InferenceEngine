from importlib import import_module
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


def saved(path: Path, node: onnx.NodeProto, inputs: list[tuple[str, int, list[int | str]]], output_type: int) -> Path:
    graph: onnx.GraphProto = helper.make_graph(
        [node],
        "node",
        [helper.make_tensor_value_info(name, kind, shape) for name, kind, shape in inputs],
        [helper.make_tensor_value_info(node.output[0], output_type, None)],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


def test_a_scalar_input_stays_a_scalar(tmp_path: Path) -> None:
    node: onnx.NodeProto = helper.make_node("Gather", ["rows", "index"], ["row"], axis=0)
    path: Path = saved(
        tmp_path / "row.onnx",
        node,
        [("rows", TensorProto.FLOAT, ["count", 2]), ("index", TensorProto.INT64, [])],
        TensorProto.FLOAT,
    )
    rows: Array = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    outputs: dict[str, Array] = cpu_model(path).run({"rows": rows, "index": np.array(1)})
    assert outputs["row"].tolist() == [3.0, 4.0]


@pytest.mark.parametrize("element_type", [np.int16, np.uint16, np.uint32, np.uint64])
def test_every_integer_type_is_run(tmp_path: Path, element_type: type[np.generic]) -> None:
    kind: int = helper.np_dtype_to_tensor_dtype(np.dtype(element_type))
    path: Path = saved(
        tmp_path / "same.onnx", helper.make_node("Identity", ["ids"], ["same"]), [("ids", kind, ["count"])], kind
    )
    model: OnnxModelRuntime = cpu_model(path)
    assert model.run({"ids": np.array([1, 2])})["same"].dtype == element_type
    assert model.run_tensors({"ids": torch.tensor([1, 2])})["same"].tolist() == [1, 2]


def test_fractions_are_not_cut_off_for_an_integer_input(model_path: Path) -> None:
    model: OnnxModelRuntime = cpu_model(model_path)
    with pytest.raises(TypeError, match=r"'ids' takes int64\. got float64"):
        model.run({"features": np.zeros((2, 3)), "ids": np.array([0.9, np.nan])})
    with pytest.raises(TypeError, match=r"'ids' takes int64. got torch\.float32"):
        model.run_tensors({"features": torch.zeros(2, 3), "ids": torch.tensor([0.9, 1.7])})


def test_a_provider_failing_during_a_run_is_not_replaced_by_the_cpu(
    monkeypatch: pytest.MonkeyPatch, model_path: Path
) -> None:
    failure: type[Exception] = import_module("onnxruntime.capi.onnxruntime_pybind11_state").EPFail
    model: OnnxModelRuntime = cpu_model(model_path)

    class FailingSession:
        def is_webgpu_graph_capture_enabled(self) -> bool:
            return False

        def run(self, *_: object) -> list[Array]:
            raise failure("the provider failed")

    monkeypatch.setattr(vars(model)["_session"], "_sess", FailingSession())
    with pytest.raises(failure):
        model.run({"features": np.zeros((1, 3)), "ids": np.zeros(1, dtype=np.int64)})


@pytest.mark.parametrize("content", [b"xx", b"", b"version https://git-lfs.github.com/spec/v1"])
def test_a_file_that_is_no_model_is_named(tmp_path: Path, content: bytes) -> None:
    path: Path = tmp_path / "bad.onnx"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=r"bad\.onnx is not an ONNX model") as raised:
        cpu_model(path)
    assert raised.value.__cause__ is not None


def test_missing_external_weights_are_a_runtime_error(tmp_path: Path) -> None:
    path: Path = tmp_path / "scale.onnx"
    weights: onnx.TensorProto = onnx.numpy_helper.from_array(np.ones((1, 3000), dtype=np.float32), "weights")
    graph: onnx.GraphProto = helper.make_graph(
        [helper.make_node("Mul", ["values", "weights"], ["scaled"])],
        "scale",
        [helper.make_tensor_value_info("values", TensorProto.FLOAT, ["batch", 3000])],
        [helper.make_tensor_value_info("scaled", TensorProto.FLOAT, ["batch", 3000])],
        [weights],
    )
    onnx.save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10),
        path,
        save_as_external_data=True,
        location="scale.data",
    )
    (tmp_path / "scale.data").unlink()
    with pytest.raises(RuntimeError, match=r"could not load .*scale\.onnx"):
        cpu_model(path)


def test_shapes_the_model_does_not_take_are_explained(tmp_path: Path) -> None:
    path: Path = tmp_path / "one_row.onnx"
    graph: onnx.GraphProto = helper.make_graph(
        [helper.make_node("Relu", ["values"], ["positive"])],
        "one_row",
        [helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, "width"])],
        [helper.make_tensor_value_info("positive", TensorProto.FLOAT, [1, "width"])],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path)
    model: OnnxModelRuntime = cpu_model(path)
    assert model.run({"values": np.ones((1, 5))})["positive"].shape == (1, 5)
    with pytest.raises(ValueError, match=r"takes the shape \[1, 'width'\]\. got \[4, 5\].*exactly 1 rows.*batch_size"):
        model.run({"values": np.ones((4, 5))})
    with pytest.raises(ValueError, match="exactly 1 rows"):
        model.run_tensors({"values": torch.ones(4, 5)})
    with pytest.raises(ValueError, match=r"got \[5\]$"):
        model.run({"values": np.ones(5)})


def test_imaginary_parts_are_not_dropped(model_path: Path) -> None:
    model: OnnxModelRuntime = cpu_model(model_path)
    features: torch.Tensor = torch.zeros(2, 3)
    ids: torch.Tensor = torch.tensor([1, 0])
    for name, inputs in (
        ("features", {"features": features + 1j, "ids": ids}),
        ("ids", {"features": features, "ids": ids + 1j}),
    ):
        with pytest.raises(TypeError, match=f"'{name}' takes .* got torch.complex64"):
            model.run_tensors(inputs)
        with pytest.raises(TypeError, match=f"'{name}' takes .* got complex64"):
            model.run({key: tensor.numpy() for key, tensor in inputs.items()})
