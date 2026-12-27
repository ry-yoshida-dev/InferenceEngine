# inference_engine

## Overview

Public package: the options choosing where and how a model runs, the runtimes executing it, tensors on its device, the ONNX export, the Triton model repository, and the export of a model as graphs that are opened again.

## Components

| Component | Description |
| --------- | ----------- |
| [options/](./options/README.md) | `Device`, `Precision` and `RuntimeKind`, which every framework shares. |
| [runtime_settings.py](./runtime_settings.py) | `RuntimeSettings`: device, precision, runtime, ONNX Runtime options and Triton server, the base of every task's settings, validated alike (precision and ONNX Runtime accelerator against the device) and opening a graph of an export. |
| [runtimes/](./runtimes/README.md) | What each framework needs to run a model: `pytorch/`, `onnx/` and `triton/`, and their common base `GraphRuntime`. |
| [graph_exports/](./graph_exports/README.md) | The export of a checkpoint to ONNX files or a Triton repository, and the manifest recording its graphs. |
| [tensors/](./tensors/README.md) | `HostUpload`, `DeviceConstant`, `WidestFloat` and `TensorRowGroups`: host values and packed tensors on a device. |
| [testing/](./testing/README.md) | `InProcessTritonServer`, which serves a Triton model repository in-process for tests. |
| [array_types.py](./array_types.py) | `Array`, the array type graphs take and return. |
