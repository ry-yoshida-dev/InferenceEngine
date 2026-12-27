# export

## Overview

The export of a checkpoint into a directory that is loaded again without it, one folder per format, written once for every task package. `ExportManifest` is the base of the JSON manifest in which a task package records what it exported.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The export to ONNX, for ONNX Runtime or a Triton server. |
| [manifest.py](./manifest.py) | `ExportManifest`: the base of every manifest dataclass, which reads and writes itself and checks its runtime and model names. |
| [manifest_file.py](./manifest_file.py) | `ExportManifestFile`: the recorded JSON object, from which any dataclass is built with errors naming the file and field. |
