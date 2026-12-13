from pathlib import Path

import numpy as np
import pytest
import torch

from inference_engine import (
    Array,
    Device,
    GraphRuntime,
    OnnxExecutionProvider,
    OnnxExporter,
    OnnxGraphRuntime,
    Precision,
    TorchGraphRuntime,
    TorchRuntime,
)


class Scorer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding: torch.nn.Embedding = torch.nn.Embedding(10, 4)
        self.projection: torch.nn.Linear = torch.nn.Linear(3, 4)

    def forward(self, features: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected: torch.Tensor = self.projection(features)
        return projected, projected + self.embedding(token_ids)


def build_scorer() -> Scorer:
    torch.manual_seed(0)
    return Scorer().eval()


def example_inputs(batch_size: int) -> dict[str, Array]:
    rng: np.random.Generator = np.random.default_rng(batch_size)
    return {
        "features": rng.standard_normal((batch_size, 3)),
        "token_ids": rng.integers(0, 10, batch_size),
    }


def torch_graph(precision: Precision = Precision.FLOAT32) -> TorchGraphRuntime:
    return TorchGraphRuntime(
        build_scorer(), TorchRuntime(Device.CPU, precision), ("features", "token_ids"), ("projected", "scores")
    )


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path: Path = tmp_path_factory.mktemp("graphs") / "scorer.onnx"
    OnnxExporter().export(
        build_scorer(),
        {"features": torch.randn(2, 3), "token_ids": torch.tensor([1, 2])},
        ("projected", "scores"),
        {"features": {0: "batch"}, "token_ids": {0: "batch"}},
        path,
    )
    return path


def test_torch_graph_names_its_outputs_and_keeps_float64_inputs_in_the_module_precision() -> None:
    graph: GraphRuntime = torch_graph()
    outputs: dict[str, Array] = graph.run(example_inputs(5))
    assert list(outputs) == ["projected", "scores"]
    assert outputs["projected"].shape == (5, 4)
    assert outputs["projected"].dtype == np.float32


def test_torch_graph_widens_bfloat16_outputs() -> None:
    outputs: dict[str, Array] = torch_graph(Precision.BFLOAT16).run(example_inputs(2))
    assert outputs["scores"].dtype == np.float32


def test_missing_and_unexpected_inputs_raise() -> None:
    graph: GraphRuntime = torch_graph()
    inputs: dict[str, Array] = example_inputs(2)
    with pytest.raises(ValueError, match=r"missing \['token_ids'\]"):
        graph.run({"features": inputs["features"]})
    with pytest.raises(ValueError, match=r"unexpected \['extra'\]"):
        graph.run({**inputs, "extra": np.zeros(1)})


def test_select_inputs_drops_features_the_graph_does_not_take() -> None:
    graph: GraphRuntime = torch_graph()
    inputs: dict[str, Array] = example_inputs(2)
    assert list(graph.select_inputs({**inputs, "attention_mask": np.ones(2)})) == ["features", "token_ids"]
    with pytest.raises(ValueError, match="missing"):
        graph.select_inputs({"features": inputs["features"]})


def test_repeated_names_raise() -> None:
    with pytest.raises(ValueError, match="unique"):
        TorchGraphRuntime(build_scorer(), TorchRuntime(Device.CPU, Precision.FLOAT32), ("a", "a"), ("b",))


def test_onnx_graph_matches_the_module_on_another_batch_size(onnx_path: Path) -> None:
    graph: OnnxGraphRuntime = OnnxGraphRuntime(onnx_path, (OnnxExecutionProvider.CPU,))
    assert graph.input_names == ("features", "token_ids")
    assert graph.output_names == ("projected", "scores")
    assert graph.providers == (OnnxExecutionProvider.CPU,)
    inputs: dict[str, Array] = example_inputs(7)
    expected: dict[str, Array] = torch_graph().run(inputs)
    outputs: dict[str, Array] = graph.run(inputs)
    for name in graph.output_names:
        np.testing.assert_allclose(outputs[name].astype(np.float64), expected[name].astype(np.float64), atol=1e-6)


def test_onnx_graph_converts_inputs_to_the_declared_types(onnx_path: Path) -> None:
    inputs: dict[str, Array] = example_inputs(3)
    outputs: dict[str, Array] = OnnxGraphRuntime.on_device(onnx_path, Device.CPU).run(
        {"features": inputs["features"].astype(np.float64), "token_ids": inputs["token_ids"].astype(np.int32)}
    )
    assert outputs["scores"].dtype == np.float32


def test_missing_graph_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OnnxGraphRuntime(tmp_path / "missing.onnx", (OnnxExecutionProvider.CPU,))


@pytest.mark.skipif(
    OnnxExecutionProvider.TENSORRT in OnnxGraphRuntime.available_providers(), reason="TensorRT is available"
)
def test_unavailable_provider_raises(onnx_path: Path) -> None:
    with pytest.raises(RuntimeError, match="TensorrtExecutionProvider"):
        OnnxGraphRuntime(onnx_path, (OnnxExecutionProvider.TENSORRT,))


def test_export_rejects_dynamic_axes_with_an_example_size_of_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        OnnxExporter().export(
            build_scorer(),
            {"features": torch.randn(1, 3), "token_ids": torch.tensor([1])},
            ("projected", "scores"),
            {"features": {0: "batch"}},
            tmp_path / "scorer.onnx",
        )


def test_export_rejects_unknown_inputs_and_suffixes(tmp_path: Path) -> None:
    inputs: dict[str, torch.Tensor] = {"features": torch.randn(2, 3), "token_ids": torch.tensor([1, 2])}
    with pytest.raises(ValueError, match="does not take"):
        OnnxExporter().export(build_scorer(), inputs, ("p", "s"), {"pixels": {0: "batch"}}, tmp_path / "s.onnx")
    with pytest.raises(ValueError, match=r"\.onnx"):
        OnnxExporter().export(build_scorer(), inputs, ("p", "s"), {}, tmp_path / "scorer.pt")
