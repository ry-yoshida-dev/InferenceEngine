# export

## Overview

The export of a checkpoint into a directory that is loaded again without it, one folder per format, written once for every task package. `ExportedModels` is the base of the JSON record in which a task package records what it exported.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The export to ONNX, for ONNX Runtime or a Triton server. |
| [models.py](./models.py) | `ExportedModels`: the base of every record dataclass, which reads and writes itself and checks its runtime and model names. |
| [json_object.py](./json_object.py) | `JsonObject`: the recorded JSON object, from which any dataclass is built with errors naming the file and field. |
