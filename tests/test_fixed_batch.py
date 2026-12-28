from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from inference_engine import (
    Array,
    CoreMLOptions,
    Device,
    OnnxAccelerator,
    OnnxExecutionProvider,
    OnnxModelRuntime,
    OnnxRuntimeOptions,
)
from inference_engine.runtimes.onnx.fixed_batch import FixedBatch

FIXED: OnnxRuntimeOptions = OnnxRuntimeOptions(
    accelerator=OnnxAccelerator.COREML, coreml=CoreMLOptions(fixed_batch_size=4)
)
needs_coreml: pytest.MarkDecorator = pytest.mark.skipif(
    OnnxExecutionProvider.COREML not in OnnxModelRuntime.available_providers(),
    reason="needs the Core ML provider of ONNX Runtime",
)


def saved_model(folder: Path, rows: int | str) -> Path:
    graph: onnx.GraphProto = helper.make_graph(
        [helper.make_node("Add", ["features", "features"], ["doubled"])],
        "double",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [rows, 3])],
        [helper.make_tensor_value_info("doubled", TensorProto.FLOAT, [rows, 3])],
    )
    path: Path = folder / "double.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 8, 9])
def test_every_call_has_the_fixed_size_and_every_row_its_output(count: int) -> None:
    sizes: list[tuple[int, int]] = []

    def model(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sizes.append((len(inputs["a"]), len(inputs["b"])))
        return {"sum": inputs["a"] + inputs["b"][:, None], "b": inputs["b"]}

    a: torch.Tensor = torch.arange(count * 2, dtype=torch.float32).reshape(count, 2)
    b: torch.Tensor = torch.arange(count) + 1
    outputs: dict[str, torch.Tensor] = FixedBatch(4).run({"a": a, "b": b}, model)
    assert sizes == [(4, 4)] * max(1, -(-count // 4))
    torch.testing.assert_close(outputs["sum"], a + b[:, None])
    assert torch.equal(outputs["b"], b)


def test_rows_that_do_not_match_are_refused() -> None:
    with pytest.raises(ValueError, match="inputs with the same number of rows"):
        FixedBatch(4).run({"a": torch.zeros(2, 1), "b": torch.zeros(3, 1)}, dict)
    with pytest.raises(ValueError, match="inputs with the same number of rows"):
        FixedBatch(4).run({"a": torch.tensor(1.0)}, dict)
    with pytest.raises(ValueError, match="outputs with one row per input row"):
        FixedBatch(4).run({"a": torch.zeros(2, 1)}, lambda inputs: {"total": inputs["a"].sum()})


@needs_coreml
@pytest.mark.parametrize("count", [0, 1, 4, 6])
def test_coreml_session_gives_the_outputs_of_the_rows_alone(tmp_path: Path, count: int) -> None:
    model: OnnxModelRuntime = OnnxModelRuntime(saved_model(tmp_path, "batch"), Device.AUTO, FIXED)
    features: Array = np.arange(count * 3, dtype=np.float32).reshape(count, 3)
    np.testing.assert_array_equal(model.run({"features": features})["doubled"], features * 2)
    tensors: dict[str, torch.Tensor] = model.run_tensors({"features": torch.from_numpy(features)})
    np.testing.assert_array_equal(tensors["doubled"].numpy(), features * 2)


@needs_coreml
def test_a_model_of_another_number_of_rows_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="takes 2 rows, not the fixed_batch_size 4"):
        OnnxModelRuntime(saved_model(tmp_path, 2), Device.AUTO, FIXED)


def test_other_accelerators_ignore_the_fixed_size(tmp_path: Path) -> None:
    options: OnnxRuntimeOptions = OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.CPU, coreml=CoreMLOptions(fixed_batch_size=4)
    )
    model: OnnxModelRuntime = OnnxModelRuntime(saved_model(tmp_path, 2), Device.CPU, options)
    assert model.run({"features": np.ones((2, 3), dtype=np.float32)})["doubled"].shape == (2, 3)
