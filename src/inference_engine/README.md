# inference_engine

## Overview

Public package: the options choosing where and how a model runs, the runtimes executing it, tensors on its device, and the export of a checkpoint, which is opened again.

## Components

| Component | Description |
| --------- | ----------- |
| [options/](./options/README.md) | `Device`, `Precision` and `RuntimeKind`, which every framework shares. |
| [runtime_settings.py](./runtime_settings.py) | `RuntimeSettings`: device, precision, batch size, runtime, ONNX Runtime options and Triton server, the `execution` section of every task's settings, validated alike (precision and ONNX Runtime accelerator against the device) and opening a model of an export. |
| [runtimes/](./runtimes/README.md) | What each framework needs to run a model: `pytorch/`, `onnx/` and `triton/`, and their common base `ModelRuntime`. |
| [export/](./export/README.md) | The export of a checkpoint, one folder per format, and the record recording what was exported. |
| [tensors/](./tensors/README.md) | `HostUploader`, `DeviceConstant`, `widest_float_dtype` and `TensorRowGroups`: host values and packed tensors on a device. |
| [testing/](./testing/README.md) | `InProcessTritonServer`, which serves a Triton model repository in-process for tests. |
| [array_types.py](./array_types.py) | `Array`, the array type models take and return. |
