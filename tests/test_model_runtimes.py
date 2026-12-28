import inspect
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from inference_engine import (
    Array,
    Device,
    ModelRuntime,
    OnnxAccelerator,
    OnnxExecutionProvider,
    OnnxExporter,
    OnnxModelRuntime,
    OnnxRuntimeOptions,
    Precision,
    TorchDevicePlacement,
    TorchModelRuntime,
    TritonModelConfig,
    TritonModelRepository,
    TritonModelRuntime,
    TritonProtocol,
)
from inference_engine.testing import InProcessInferInput, InProcessTritonServer


class Scorer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding: torch.nn.Embedding = torch.nn.Embedding(10, 4)
        self.projection: torch.nn.Linear = torch.nn.Linear(3, 4)

    def forward(self, features: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected: torch.Tensor = self.projection(features)
        return projected, projected + self.embedding(token_ids)


class SizeFixingUpscaler(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(images, size=(int(images.shape[2]) * 2, 16))


def build_scorer() -> Scorer:
    torch.manual_seed(0)
    return Scorer().eval()


def example_inputs(batch_size: int) -> dict[str, Array]:
    rng: np.random.Generator = np.random.default_rng(batch_size)
    return {
        "features": rng.standard_normal((batch_size, 3)),
        "token_ids": rng.integers(0, 10, batch_size),
    }


def torch_model(precision: Precision = Precision.FLOAT32) -> TorchModelRuntime:
    return TorchModelRuntime(
        build_scorer(), TorchDevicePlacement(Device.CPU, precision), ("features", "token_ids"), ("projected", "scores")
    )


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path: Path = tmp_path_factory.mktemp("models") / "scorer.onnx"
    OnnxExporter().export(
        build_scorer(),
        {"features": torch.randn(2, 3), "token_ids": torch.tensor([1, 2])},
        ("projected", "scores"),
        {"features": {0: "batch"}, "token_ids": {0: "batch"}},
        path,
    )
    return path


def test_torch_model_names_its_outputs_and_keeps_float64_inputs_in_the_module_precision() -> None:
    model: ModelRuntime = torch_model()
    outputs: dict[str, Array] = model.run(example_inputs(5))
    assert list(outputs) == ["projected", "scores"]
    assert outputs["projected"].shape == (5, 4)
    assert outputs["projected"].dtype == np.float32


def test_torch_model_widens_bfloat16_outputs() -> None:
    outputs: dict[str, Array] = torch_model(Precision.BFLOAT16).run(example_inputs(2))
    assert outputs["scores"].dtype == np.float32


def tensors_of(inputs: dict[str, Array]) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(values) for name, values in inputs.items()}


def test_torch_model_runs_tensors_in_the_module_precision_without_numpy() -> None:
    inputs: dict[str, Array] = example_inputs(4)
    expected: dict[str, Array] = torch_model().run(inputs)
    outputs: dict[str, torch.Tensor] = torch_model(Precision.BFLOAT16).run_tensors(tensors_of(inputs))
    assert list(outputs) == ["projected", "scores"]
    assert outputs["scores"].dtype == torch.bfloat16
    assert not outputs["scores"].requires_grad
    np.testing.assert_allclose(outputs["scores"].float().numpy(), expected["scores"].astype(np.float64), atol=0.1)
    float_outputs: dict[str, torch.Tensor] = torch_model().run_tensors(tensors_of(inputs))
    assert torch_model().tensor_device == torch.device("cpu")
    for name, values in expected.items():
        np.testing.assert_array_equal(float_outputs[name].numpy(), values)
    with pytest.raises(ValueError, match=r"missing \['token_ids'\]"):
        torch_model().run_tensors({"features": torch.zeros(2, 3)})


def test_onnx_model_runs_tensors_of_the_module_on_the_cpu(onnx_path: Path) -> None:
    inputs: dict[str, Array] = example_inputs(3)
    expected: dict[str, Array] = torch_model().run(inputs)
    tensors: dict[str, torch.Tensor] = tensors_of(inputs)
    tensors["features"] = tensors["features"].to(torch.bfloat16)
    outputs: dict[str, torch.Tensor] = OnnxModelRuntime(onnx_path, Device.CPU).run_tensors(tensors)
    assert outputs["scores"].device.type == "cpu"
    assert outputs["scores"].dtype == torch.float32
    np.testing.assert_allclose(outputs["scores"].numpy(), expected["scores"].astype(np.float64), atol=0.05)


def test_missing_and_unexpected_inputs_raise() -> None:
    model: ModelRuntime = torch_model()
    inputs: dict[str, Array] = example_inputs(2)
    with pytest.raises(ValueError, match=r"missing \['token_ids'\]"):
        model.run({"features": inputs["features"]})
    with pytest.raises(ValueError, match=r"unexpected \['extra'\]"):
        model.run({**inputs, "extra": np.zeros(1)})


def test_select_inputs_drops_features_the_model_does_not_take() -> None:
    model: ModelRuntime = torch_model()
    inputs: dict[str, Array] = example_inputs(2)
    assert list(model.select_inputs({**inputs, "attention_mask": np.ones(2)})) == ["features", "token_ids"]
    with pytest.raises(ValueError, match="missing"):
        model.select_inputs({"features": inputs["features"]})


def test_repeated_names_raise() -> None:
    with pytest.raises(ValueError, match="unique"):
        TorchModelRuntime(build_scorer(), TorchDevicePlacement(Device.CPU, Precision.FLOAT32), ("a", "a"), ("b",))


def test_onnx_model_matches_the_module_on_another_batch_size(onnx_path: Path) -> None:
    model: OnnxModelRuntime = OnnxModelRuntime(onnx_path, Device.CPU)
    assert model.input_names == ("features", "token_ids")
    assert model.output_names == ("projected", "scores")
    assert model.providers == (OnnxExecutionProvider.CPU,)
    inputs: dict[str, Array] = example_inputs(7)
    expected: dict[str, Array] = torch_model().run(inputs)
    outputs: dict[str, Array] = model.run(inputs)
    for name in model.output_names:
        np.testing.assert_allclose(outputs[name].astype(np.float64), expected[name].astype(np.float64), atol=1e-6)


def test_onnx_model_converts_inputs_to_the_declared_types(onnx_path: Path) -> None:
    inputs: dict[str, Array] = example_inputs(3)
    outputs: dict[str, Array] = OnnxModelRuntime(onnx_path, Device.CPU).run(
        {"features": inputs["features"].astype(np.float64), "token_ids": inputs["token_ids"].astype(np.int32)}
    )
    assert outputs["scores"].dtype == np.float32


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OnnxModelRuntime(tmp_path / "missing.onnx", Device.CPU)


@pytest.mark.skipif(
    OnnxExecutionProvider.TENSORRT in OnnxModelRuntime.available_providers(), reason="TensorRT is available"
)
def test_unavailable_provider_raises(onnx_path: Path) -> None:
    with pytest.raises(RuntimeError, match="TensorrtExecutionProvider"):
        OnnxModelRuntime(onnx_path, Device.CUDA, OnnxRuntimeOptions(accelerator=OnnxAccelerator.TENSORRT))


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


@pytest.fixture(scope="module")
def triton_repository(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root: Path = tmp_path_factory.mktemp("model_repository")
    OnnxExporter().export(
        build_scorer(),
        {"features": torch.randn(2, 3), "token_ids": torch.tensor([1, 2])},
        ("projected", "scores"),
        {"features": {0: "batch"}, "token_ids": {0: "batch"}},
        TritonModelRepository(root).add_model("scorer", TritonModelConfig()),
    )
    return root


def serve(monkeypatch: pytest.MonkeyPatch, repository: Path, protocol: TritonProtocol) -> InProcessTritonServer:
    server: InProcessTritonServer = InProcessTritonServer(repository, protocol, "localhost:8000")
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    return server


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_model_matches_the_module_and_converts_inputs(
    monkeypatch: pytest.MonkeyPatch, triton_repository: Path, protocol: TritonProtocol
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_repository, protocol)
    model: TritonModelRuntime = TritonModelRuntime("localhost:8000", "scorer", protocol)
    assert model.input_names == ("features", "token_ids")
    assert model.output_names == ("projected", "scores")
    assert model.model_name == "scorer"
    assert model.tensor_device == torch.device("cpu")
    inputs: dict[str, Array] = example_inputs(6)
    expected: dict[str, Array] = torch_model().run(inputs)
    outputs: dict[str, Array] = model.run(
        {"features": inputs["features"].astype(np.float64), "token_ids": inputs["token_ids"].astype(np.int32)}
    )
    for name in model.output_names:
        np.testing.assert_allclose(outputs[name].astype(np.float64), expected[name].astype(np.float64), atol=1e-6)
    assert server.requests == ["scorer"]


def test_triton_model_that_is_not_ready_raises(monkeypatch: pytest.MonkeyPatch, triton_repository: Path) -> None:
    serve(monkeypatch, triton_repository, TritonProtocol.HTTP)
    with pytest.raises(RuntimeError, match="not ready"):
        TritonModelRuntime("localhost:8000", "missing")
    with pytest.raises(ConnectionError, match="localhost:8001"):
        TritonModelRuntime("localhost:8001", "scorer")


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"inputs": [{"name": "text", "datatype": "BYTES"}], "outputs": []}, "BYTES"),
        ({"inputs": [{"name": "features"}], "outputs": []}, "datatype"),
    ],
)
def test_triton_inputs_of_unsupported_types_and_malformed_metadata_raise(
    monkeypatch: pytest.MonkeyPatch, triton_repository: Path, metadata: dict[str, object], message: str
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_repository, TritonProtocol.HTTP)

    def describe(model_name: str, model_version: str, **options: bool) -> object:
        return metadata

    monkeypatch.setattr(server, "get_model_metadata", describe)
    with pytest.raises(TypeError, match=message):
        TritonModelRuntime("localhost:8000", "scorer")


def test_in_process_server_rejects_requests_triton_would_reject(
    monkeypatch: pytest.MonkeyPatch, triton_repository: Path
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_repository, TritonProtocol.GRPC)
    with pytest.raises(ValueError, match="as_json"):
        server.get_model_metadata("scorer", "")
    features: InProcessInferInput = InProcessInferInput("features", [2, 3], "FP32")
    with pytest.raises(ValueError, match="does not hold"):
        server.infer("scorer", [features], "", ["scores"])
    features.set_data_from_numpy(np.zeros((2, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="float64"):
        server.infer("scorer", [features], "", ["scores"])
    with pytest.raises(ValueError, match="not served"):
        server.infer("scorer", [features], "2", ["scores"])


def test_triton_needs_a_url_a_model_name_and_tritonclient(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="url"):
        TritonModelRuntime(" ", "scorer")
    with pytest.raises(ValueError, match="model_name"):
        TritonModelRuntime("localhost:8000", "")
    monkeypatch.setitem(sys.modules, TritonProtocol.GRPC.client_module, None)
    with pytest.raises(ModuleNotFoundError, match=r"inference-engine\[triton\]"):
        TritonModelRuntime("localhost:8000", "scorer", TritonProtocol.GRPC)


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_tritonclient_offers_what_the_triton_model_calls(protocol: TritonProtocol) -> None:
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


def test_export_refuses_a_module_that_fixes_a_dynamic_axis(tmp_path: Path) -> None:
    path: Path = tmp_path / "models" / "upscaler.onnx"
    with pytest.raises(ValueError, match=r"images\[2\] \(height\) to 8"):
        OnnxExporter().export(
            SizeFixingUpscaler(),
            {"images": torch.rand(2, 3, 8, 8)},
            ("upscaled",),
            {"images": {0: "batch", 2: "height"}},
            path,
        )
    assert not path.parent.exists()


class SwappedInputs(torch.nn.Module):
    def forward(self, first: torch.Tensor, second: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return first - 2 * second, first


def test_export_needs_a_name_for_every_output(tmp_path: Path) -> None:
    inputs: dict[str, torch.Tensor] = {"first": torch.rand(2, 3), "second": torch.rand(2, 3)}
    for names in (("difference",), ("difference", "first_again", "third")):
        with pytest.raises(ValueError, match="returns 2 tensors"):
            OnnxExporter().export(SwappedInputs(), inputs, names, {}, tmp_path / "models" / "swapped.onnx")
    assert not (tmp_path / "models").exists()


def test_inputs_are_named_whatever_the_order_of_the_examples(tmp_path: Path) -> None:
    path: Path = tmp_path / "swapped.onnx"
    inputs: dict[str, torch.Tensor] = {"second": torch.rand(2, 3), "first": torch.rand(2, 3)}
    OnnxExporter().export(SwappedInputs(), inputs, ("difference", "same"), {}, path)
    outputs: dict[str, Array] = OnnxModelRuntime(path, Device.CPU).run(
        {"first": np.full((2, 3), 1.0), "second": np.full((2, 3), 10.0)}
    )
    assert np.all(outputs["difference"] == -19.0)


class Anchored(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchors: torch.nn.Buffer = torch.nn.Buffer(torch.ones(3))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return features, self.anchors


def test_outputs_of_the_module_may_be_changed_without_changing_the_module_or_the_inputs() -> None:
    model: TorchModelRuntime = TorchModelRuntime(
        Anchored(), TorchDevicePlacement(Device.CPU, Precision.FLOAT32), ("features",), ("features", "anchors")
    )
    features: Array = np.zeros(3, dtype=np.float32)
    outputs: dict[str, Array] = model.run({"features": features})
    for values in outputs.values():
        values.fill(7.0)
    assert features.tolist() == [0.0, 0.0, 0.0]
    assert model.run({"features": features})["anchors"].tolist() == [1.0, 1.0, 1.0]


def test_triton_outputs_are_writable_and_every_thread_has_a_client(
    monkeypatch: pytest.MonkeyPatch, triton_repository: Path
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_repository, TritonProtocol.HTTP)
    module: SimpleNamespace = server.client_module()
    connected: list[int] = []

    def connect(url: str) -> InProcessTritonServer:
        connected.append(get_ident())
        return server

    module.InferenceServerClient = connect
    monkeypatch.setitem(sys.modules, TritonProtocol.HTTP.client_module, module)
    model: TritonModelRuntime = TritonModelRuntime("localhost:8000", "scorer")
    with ThreadPoolExecutor(1) as executor:
        for _ in range(2):
            outputs: dict[str, Array] = executor.submit(model.run, example_inputs(2)).result()
            outputs["scores"].fill(1.0)
    model.run(example_inputs(2))
    assert len(connected) == len(set(connected)) == 2


def test_triton_refuses_fractions_for_integer_inputs(monkeypatch: pytest.MonkeyPatch, triton_repository: Path) -> None:
    serve(monkeypatch, triton_repository, TritonProtocol.HTTP)
    model: TritonModelRuntime = TritonModelRuntime("localhost:8000", "scorer")
    with pytest.raises(TypeError, match="'token_ids' takes int64"):
        model.run({"features": np.zeros((2, 3)), "token_ids": np.array([0.5, 1.5])})


def test_run_tensors_does_not_copy_inputs_that_are_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, triton_repository: Path
) -> None:
    serve(monkeypatch, triton_repository, TritonProtocol.HTTP)
    model: TritonModelRuntime = TritonModelRuntime("localhost:8000", "scorer")
    features: torch.Tensor = torch.zeros(2, 3)
    sent: list[Array] = []
    send: Callable[[InProcessInferInput, Array], InProcessInferInput] = InProcessInferInput.set_data_from_numpy

    def record(request: InProcessInferInput, values: Array) -> InProcessInferInput:
        sent.append(values)
        return send(request, values)

    monkeypatch.setattr(InProcessInferInput, "set_data_from_numpy", record)
    model.run_tensors({"features": features, "token_ids": torch.tensor([1, 2])})
    assert np.shares_memory(sent[0], features.numpy())
