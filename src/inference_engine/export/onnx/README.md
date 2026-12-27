# onnx

## Overview

The export of PyTorch models to ONNX. `OnnxExportSettings` says whether ONNX files or Triton models are made, a task package describes its loaded checkpoint as an `OnnxCheckpointSource`, and `OnnxCheckpointExporter` does the rest. `RuntimeSettings.open_model` opens a model again by its recorded name.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `OnnxExportSettings`: ONNX files or a Triton repository, model names and serving options; builds from a Hydra section. |
| [checkpoint_exporter.py](./checkpoint_exporter.py) | `OnnxCheckpointExporter`: exports the models of a checkpoint and saves their companions and manifest. |
| [checkpoint_source.py](./checkpoint_source.py) | `OnnxCheckpointSource`: what a task package tells of its checkpoint. |
| [model_source.py](./model_source.py) | `OnnxModelSource`: one module to export, with its example inputs, output names and dynamic axes. |
| [exporter.py](./exporter.py) | `OnnxExporter`: saves one PyTorch module as an ONNX file with dynamic axes. |
| [target.py](./target.py) | `OnnxExportTarget`: the destination of each model of an export, by role. |
| [targets/](./targets/README.md) | The targets: files for ONNX Runtime and a Triton model repository. |
| [destination.py](./destination.py) | `OnnxDestination`: the name to record and the path to export one model to. |

## Examples

```python
@dataclass(frozen=True, kw_only=True)
class ClassifierManifest(ExportManifest):
    MANIFEST_FILE: ClassVar[str] = "classifier.json"
    EXPORT_KIND: ClassVar[str] = "classifier"

    classifier: str

    def recorded_models(self) -> Mapping[str, str]:
        return {"classifier": self.classifier}


class ClassifierSource(OnnxCheckpointSource[ClassifierManifest]):
    def models(self) -> Mapping[str, OnnxModelSource]:
        inputs = {"pixel_values": torch.zeros(2, 3, 224, 224)}
        return {"classifier": OnnxModelSource(module=classifier, example_inputs=inputs, output_names=("logits",))}

    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        image_processor.save_pretrained(directory)

    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ClassifierManifest:
        return ClassifierManifest(runtime=runtime, classifier=model_names["classifier"])


directory = Path("export")
OnnxExportSettings().exporter(directory, "publisher/classifier").export_checkpoint(ClassifierSource())

manifest = ClassifierManifest.read(directory)
model = RuntimeSettings(runtime=manifest.runtime).open_model(directory, manifest.classifier)
```
