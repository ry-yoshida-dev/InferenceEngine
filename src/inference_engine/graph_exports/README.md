# graph_exports

## Overview

Where the graphs of an exported model go and how they run again, written once for every task package: a target picks the file or Triton model of each graph by its role, `ExportedGraphOptions` opens a graph by the recorded name in ONNX Runtime or on a Triton server, and `ExportManifestFile` reads and writes the JSON manifest in which a task package records those names with its own fields. `RuntimeSettings` holds the device, precision, runtime and exported-graph options every task's settings inherit.

## Components

| Component | Description |
| --------- | ----------- |
| [graph_export_target.py](./graph_export_target.py) | `GraphExportTarget`: the destination of each graph of an export, by role. |
| [onnx_file_target.py](./onnx_file_target.py) | `OnnxFileTarget`: `<role>.onnx` files in one directory, for ONNX Runtime. |
| [triton_repository_target.py](./triton_repository_target.py) | `TritonRepositoryTarget`: `<prefix>_<role>` models of a Triton model repository. |
| [graph_destination.py](./graph_destination.py) | `GraphDestination`: the name to record and the path to export one graph to. |
| [export_manifest_file.py](./export_manifest_file.py) | `ExportManifestFile`: the JSON manifest of an export directory, with typed accessors, enum values and the checks every manifest shares. |
| [exported_graph_options.py](./exported_graph_options.py) | `ExportedGraphOptions`: ONNX Runtime options and the Triton server, opening a graph by its recorded name. |
| [runtime_settings.py](./runtime_settings.py) | `RuntimeSettings`: device, precision, runtime and exported-graph options, the base of every task's settings, validated alike (precision and ONNX Runtime accelerator against the device) and opening a graph of an export. |

## Examples

```python
target = OnnxFileTarget(Path("export"))  # or TritonRepositoryTarget(TritonModelRepository(...), "clip", config)
destination = target.destination("image_encoder")
OnnxExporter().export(encoder, example_inputs, ("embeddings",), {"pixel_values": {0: "batch"}}, destination.path)
# record target.runtime and destination.name in a manifest (ExportManifestFile.write), then later:
graph = ExportedGraphOptions().open(target.runtime, Device.AUTO, Path("export"), destination.name)
# task settings inheriting RuntimeSettings open it with their own runtime and device:
graph = settings.open_graph(Path("export"), destination.name)
```
