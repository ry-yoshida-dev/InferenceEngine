# graph_exports

## Overview

The export of a checkpoint, written once for every task package. `GraphExportSettings` says whether ONNX files or Triton models are made and `GraphExporter` makes them, so a package only names the graphs of its model. `ExportManifest` is the base of the JSON manifest in which a task package records those names with its own fields. `RuntimeSettings` opens a graph again by its recorded name.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `GraphExportSettings`: ONNX files or a Triton repository, model names and serving options; builds from a Hydra section. |
| [exporter.py](./exporter.py) | `GraphExporter`: exports each graph by its role and returns the name to record. |
| [target.py](./target.py) | `GraphExportTarget`: the destination of each graph of an export, by role. |
| [onnx_file_target.py](./onnx_file_target.py) | `OnnxFileTarget`: `<role>.onnx` files in one directory, for ONNX Runtime. |
| [triton_repository_target.py](./triton_repository_target.py) | `TritonRepositoryTarget`: `<prefix>_<role>` models of a Triton model repository. |
| [destination.py](./destination.py) | `GraphDestination`: the name to record and the path to export one graph to. |
| [manifest.py](./manifest.py) | `ExportManifest`: the base of every manifest dataclass, which reads and writes itself and checks its runtime and graph names. |
| [manifest_file.py](./manifest_file.py) | `ExportManifestFile`: the recorded JSON object, from which any dataclass is built with errors naming the file and field. |

## Examples

```python
@dataclass(frozen=True, kw_only=True)
class ClassifierManifest(ExportManifest):
    MANIFEST_FILE: ClassVar[str] = "classifier.json"
    EXPORT_KIND: ClassVar[str] = "classifier"

    logit_scale: float
    image_encoder: str

    def recorded_graphs(self) -> Mapping[str, str]:
        return {"image_encoder": self.image_encoder}


directory = Path("export")
export = GraphExportSettings(runtime=RuntimeKind.TRITON).exporter(directory, "openai/clip-vit-base-patch32")
image_encoder = export.export("image_encoder", encoder, {"pixel_values": example_pixels}, ("embeddings",))
ClassifierManifest(runtime=export.runtime, logit_scale=100.0, image_encoder=image_encoder).write(directory)

manifest = ClassifierManifest.read(directory)
graph = RuntimeSettings(runtime=manifest.runtime).open_graph(directory, manifest.image_encoder)
```
