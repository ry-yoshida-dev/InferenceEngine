import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import ClassVar

import pytest

from inference_engine import ExportManifest, ExportManifestFile, Precision, RuntimeKind


class ScoreActivation(Enum):
    SIGMOID = "sigmoid"
    SOFTMAX = "softmax"


@dataclass(frozen=True, kw_only=True)
class ClassifierManifest(ExportManifest):
    """Two models, numbers and optional fields, as the classifiers and encoders record."""

    MANIFEST_FILE: ClassVar[str] = "classifier.json"
    EXPORT_KIND: ClassVar[str] = "classifier"

    runtime: RuntimeKind = RuntimeKind.ONNX
    precision: Precision
    token_limit: int
    logit_scale: float
    image_encoder: str = "image_encoder.onnx"
    text_encoder: str | None = None
    logit_bias: float | None = None
    score_activation: ScoreActivation | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.token_limit <= 0:
            raise ValueError(f"token_limit must be positive. got {self.token_limit}")

    def recorded_models(self) -> Mapping[str, str]:
        models: dict[str, str] = {"image_encoder": self.image_encoder}
        return models if self.text_encoder is None else models | {"text_encoder": self.text_encoder}


@dataclass(frozen=True, kw_only=True)
class TrackerManifest(ExportManifest):
    """Models by role and a nested model configuration, as the point tracker records."""

    MANIFEST_FILE: ClassVar[str] = "tracker.json"
    EXPORT_KIND: ClassVar[str] = "tracker"

    model_names: dict[str, str]
    configuration: dict[str, object] = field(default_factory=dict[str, object])

    def recorded_models(self) -> Mapping[str, str]:
        return self.model_names


@dataclass(frozen=True)
class TrackerConfiguration:
    height: int
    score: float

    def __post_init__(self) -> None:
        if min(self.height, self.score) <= 0:
            raise ValueError("values must be positive.")


REQUIRED: dict[str, object] = {"precision": "float32", "token_limit": 77, "logit_scale": 100.0}


def write_classifier(directory: Path, **values: object) -> None:
    (directory / ClassifierManifest.MANIFEST_FILE).write_text(json.dumps(REQUIRED | values), encoding="utf-8")


@pytest.mark.parametrize(
    "manifest",
    [
        ClassifierManifest(precision=Precision.FLOAT16, token_limit=77, logit_scale=2.0),
        ClassifierManifest(
            runtime=RuntimeKind.TRITON,
            precision=Precision.FLOAT32,
            token_limit=64,
            logit_scale=117.33,
            image_encoder="clip_image_encoder",
            text_encoder="clip_text_encoder",
            logit_bias=-12.9,
            score_activation=ScoreActivation.SIGMOID,
        ),
        TrackerManifest(
            runtime=RuntimeKind.ONNX, model_names={"drift": "drift.onnx"}, configuration={"height": 256, "score": 0.5}
        ),
    ],
)
def test_manifests_round_trip(manifest: ExportManifest, tmp_path: Path) -> None:
    manifest.write(tmp_path)
    document: dict[str, object] = json.loads((tmp_path / manifest.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert document["runtime"] == manifest.runtime.value
    assert type(manifest).read(tmp_path) == manifest


def test_earlier_exports_lacking_fields_with_defaults_are_read(tmp_path: Path) -> None:
    write_classifier(tmp_path)
    assert ClassifierManifest.read(tmp_path) == ClassifierManifest(
        precision=Precision.FLOAT32, token_limit=77, logit_scale=100.0
    )


def test_numbers_without_a_fraction_are_read_as_floats(tmp_path: Path) -> None:
    write_classifier(tmp_path, logit_scale=100, logit_bias=0)
    manifest: ClassifierManifest = ClassifierManifest.read(tmp_path)
    assert (type(manifest.logit_scale), type(manifest.logit_bias)) == (float, float)


def test_a_directory_without_a_manifest_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no classifier export in .*: classifier\.json is missing"):
        ClassifierManifest.read(tmp_path)
    (tmp_path / "classifier.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        ClassifierManifest.read(tmp_path)


def test_every_missing_field_is_named(tmp_path: Path) -> None:
    (tmp_path / "classifier.json").write_text('{"token_limit": 77}', encoding="utf-8")
    with pytest.raises(KeyError, match=r"classifier\.json lacks \['precision', 'logit_scale'\]"):
        ClassifierManifest.read(tmp_path)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"token_limit": "77"}, r"token_limit in .*classifier\.json must be int\. got '77'"),
        ({"token_limit": True}, r"token_limit in .* must be int\. got True"),
        ({"token_limit": 77.0}, r"token_limit in .* must be int\. got 77\.0"),
        ({"token_limit": None}, r"token_limit in .* must be int\. got None"),
        ({"logit_scale": True}, r"logit_scale in .* must be float\. got True"),
        ({"logit_bias": "0"}, r"logit_bias in .* must be float\. got '0'"),
        ({"image_encoder": 3}, r"image_encoder in .* must be str\. got 3"),
        ({"text_encoder": 3}, r"text_encoder in .* must be str\. got 3"),
        ({"runtime": 3}, r"runtime in .* must be str\. got 3"),
        ({"score_activation": 3}, r"score_activation in .* must be str\. got 3"),
    ],
)
def test_values_of_the_wrong_type_are_named(values: dict[str, object], message: str, tmp_path: Path) -> None:
    write_classifier(tmp_path, **values)
    with pytest.raises(TypeError, match=message):
        ClassifierManifest.read(tmp_path)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"runtime": "tensorflow"}, "'tensorflow' is not a valid RuntimeKind"),
        ({"score_activation": "relu"}, "relu"),
        ({"schema": 2}, "Unexpected keys.*schema"),
        ({"token_limit": 0}, "token_limit must be positive"),
        ({"runtime": "pytorch"}, "ONNX Runtime or Triton"),
        ({"image_encoder": " "}, r"blank: \['image_encoder'\]"),
    ],
)
def test_refused_values_are_reported_with_the_file(values: dict[str, object], message: str, tmp_path: Path) -> None:
    write_classifier(tmp_path, **values)
    with pytest.raises(ValueError, match=rf"classifier\.json: .*{message}"):
        ClassifierManifest.read(tmp_path)


@pytest.mark.parametrize("model_names", [{"drift": 3}, ["drift.onnx"], None])
def test_model_names_by_role_must_be_strings(model_names: object, tmp_path: Path) -> None:
    values: dict[str, object] = {"runtime": "onnx", "model_names": model_names}
    (tmp_path / "tracker.json").write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(TypeError, match=r"tracker\.json.*") as error:
        TrackerManifest.read(tmp_path)
    assert "model_names" in str(error.value)


def test_a_nested_object_builds_its_own_dataclass(tmp_path: Path) -> None:
    path: Path = tmp_path / "tracker.json"
    assert ExportManifestFile(path, {"height": 256, "score": 1}).build(TrackerConfiguration) == TrackerConfiguration(
        256, 1.0
    )
    with pytest.raises(TypeError, match=r"height in .*tracker\.json must be int\. got '256'"):
        ExportManifestFile(path, {"height": "256", "score": 1.0}).build(TrackerConfiguration)
    with pytest.raises(TypeError, match="Path is not a dataclass"):
        ExportManifestFile(path, {}).build(Path)


def test_manifests_refuse_pytorch_and_blank_model_names() -> None:
    with pytest.raises(ValueError, match="ONNX Runtime or Triton"):
        TrackerManifest(runtime=RuntimeKind.PYTORCH, model_names={"drift": "drift.onnx"})
    with pytest.raises(ValueError, match=r"blank: \['decoder'\]"):
        TrackerManifest(runtime=RuntimeKind.TRITON, model_names={"encoder": "clip_encoder", "decoder": " "})
