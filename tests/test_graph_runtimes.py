import inspect
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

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
    TritonGraphRuntime,
    TritonProtocol,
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


class FakeInferInput:
    def __init__(self, name: str, shape: list[int], datatype: str) -> None:
        self.name: str = name
        self.shape: list[int] = shape
        self.datatype: str = datatype
        self.data: Array | None = None

    def set_data_from_numpy(self, input_tensor: Array) -> "FakeInferInput":
        self.data = input_tensor
        return self


class FakeInferResult:
    def __init__(self, outputs: dict[str, Array]) -> None:
        self.outputs: dict[str, Array] = outputs

    def as_numpy(self, name: str) -> Array | None:
        return self.outputs.get(name)


class FakeTritonClient:
    """Serves one ONNX graph in-process the way a Triton server answers ``tritonclient``."""

    DATATYPES: ClassVar[dict[str, str]] = {"float32": "FP32", "int64": "INT64"}

    def __init__(self, graph: OnnxGraphRuntime, protocol: TritonProtocol, metadata: dict[str, object]) -> None:
        self.graph: OnnxGraphRuntime = graph
        self.protocol: TritonProtocol = protocol
        self.metadata: dict[str, object] = metadata
        self.is_ready: bool = True

    def is_model_ready(self, model_name: str, model_version: str) -> bool:
        return self.is_ready and model_name == "scorer" and model_version == ""

    def get_model_metadata(self, model_name: str, model_version: str, **options: bool) -> object:
        assert options == ({"as_json": True} if self.protocol is TritonProtocol.GRPC else {})
        return self.metadata

    def infer(
        self, model_name: str, inputs: Sequence[FakeInferInput], model_version: str, outputs: Sequence[object]
    ) -> FakeInferResult:
        assert model_name == "scorer"
        assert model_version == ""
        feed: dict[str, Array] = {}
        for request in inputs:
            assert request.data is not None
            assert list(request.data.shape) == request.shape
            assert self.DATATYPES[str(request.data.dtype)] == request.datatype
            feed[request.name] = request.data
        computed: dict[str, Array] = self.graph.run(feed)
        return FakeInferResult({str(name): computed[str(name)] for name in outputs})


def scorer_metadata() -> dict[str, object]:
    return {
        "name": "scorer",
        "inputs": [
            {"name": "features", "datatype": "FP32", "shape": [-1, 3]},
            {"name": "token_ids", "datatype": "INT64", "shape": [-1]},
        ],
        "outputs": [
            {"name": "projected", "datatype": "FP32", "shape": [-1, 4]},
            {"name": "scores", "datatype": "FP32", "shape": [-1, 4]},
        ],
    }


def serve(
    monkeypatch: pytest.MonkeyPatch,
    onnx_path: Path,
    protocol: TritonProtocol,
    metadata: dict[str, object] | None = None,
) -> FakeTritonClient:
    client: FakeTritonClient = FakeTritonClient(
        OnnxGraphRuntime(onnx_path, (OnnxExecutionProvider.CPU,)),
        protocol,
        scorer_metadata() if metadata is None else metadata,
    )

    def connect(url: str) -> FakeTritonClient:
        assert url == "localhost:8000"
        return client

    def request_output(name: str) -> str:
        return name

    module: SimpleNamespace = SimpleNamespace(
        InferenceServerClient=connect, InferInput=FakeInferInput, InferRequestedOutput=request_output
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, module)
    return client


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_graph_matches_the_module_and_converts_inputs(
    monkeypatch: pytest.MonkeyPatch, onnx_path: Path, protocol: TritonProtocol
) -> None:
    serve(monkeypatch, onnx_path, protocol)
    graph: TritonGraphRuntime = TritonGraphRuntime("localhost:8000", "scorer", protocol)
    assert graph.input_names == ("features", "token_ids")
    assert graph.output_names == ("projected", "scores")
    assert graph.model_name == "scorer"
    inputs: dict[str, Array] = example_inputs(6)
    expected: dict[str, Array] = torch_graph().run(inputs)
    outputs: dict[str, Array] = graph.run(
        {"features": inputs["features"].astype(np.float64), "token_ids": inputs["token_ids"].astype(np.int32)}
    )
    for name in graph.output_names:
        np.testing.assert_allclose(outputs[name].astype(np.float64), expected[name].astype(np.float64), atol=1e-6)


def test_triton_model_that_is_not_ready_raises(monkeypatch: pytest.MonkeyPatch, onnx_path: Path) -> None:
    serve(monkeypatch, onnx_path, TritonProtocol.HTTP).is_ready = False
    with pytest.raises(RuntimeError, match="not ready"):
        TritonGraphRuntime("localhost:8000", "scorer")


def test_triton_inputs_of_unsupported_types_and_malformed_metadata_raise(
    monkeypatch: pytest.MonkeyPatch, onnx_path: Path
) -> None:
    metadata: dict[str, object] = scorer_metadata()
    metadata["inputs"] = [{"name": "text", "datatype": "BYTES", "shape": [-1]}]
    serve(monkeypatch, onnx_path, TritonProtocol.HTTP, metadata)
    with pytest.raises(TypeError, match="BYTES"):
        TritonGraphRuntime("localhost:8000", "scorer")
    serve(monkeypatch, onnx_path, TritonProtocol.HTTP, {"inputs": [{"name": "features"}], "outputs": []})
    with pytest.raises(TypeError, match="datatype"):
        TritonGraphRuntime("localhost:8000", "scorer")


def test_triton_needs_a_url_a_model_name_and_tritonclient(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="url"):
        TritonGraphRuntime(" ", "scorer")
    with pytest.raises(ValueError, match="model_name"):
        TritonGraphRuntime("localhost:8000", "")
    monkeypatch.setitem(sys.modules, TritonProtocol.GRPC.client_module, None)
    with pytest.raises(ModuleNotFoundError, match=r"inference-engine\[triton\]"):
        TritonGraphRuntime("localhost:8000", "scorer", TritonProtocol.GRPC)


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_tritonclient_offers_what_the_triton_graph_calls(protocol: TritonProtocol) -> None:
    module: ModuleType = pytest.importorskip(protocol.client_module)
    client_type: type = module.InferenceServerClient
    assert next(iter(inspect.signature(client_type).parameters)) == "url"
    is_model_ready: Callable[..., object] = inspect.getattr_static(client_type, "is_model_ready")
    assert list(inspect.signature(is_model_ready).parameters)[1:3] == ["model_name", "model_version"]
    infer_parameters: list[str] = list(inspect.signature(inspect.getattr_static(client_type, "infer")).parameters)
    assert infer_parameters[1:3] == ["model_name", "inputs"]
    assert {"model_version", "outputs"} <= set(infer_parameters)
    get_model_metadata: Callable[..., object] = inspect.getattr_static(client_type, "get_model_metadata")
    metadata_parameters: set[str] = set(inspect.signature(get_model_metadata).parameters)
    assert ("as_json" in metadata_parameters) is (protocol is TritonProtocol.GRPC)
    module.InferInput("features", [2, 3], "FP32").set_data_from_numpy(np.zeros((2, 3), dtype=np.float32))
    module.InferRequestedOutput("scores")
