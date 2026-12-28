# runtimes

## Overview

What each framework needs to run a model, one folder per value of `RuntimeKind`. Task packages use the same `ModelRuntime` whichever one is chosen.

## Components

| Component | Description |
| --------- | ----------- |
| [model_runtime.py](./model_runtime.py) | `ModelRuntime`, the base of runtimes executing a model that takes and returns named arrays. |
| [pytorch/](./pytorch/README.md) | `TorchDevicePlacement`, which places models and inputs on a device and precision, and `TorchModelRuntime`. |
| [onnx/](./onnx/README.md) | `OnnxModelRuntime` and the ONNX Runtime options. |
| [triton/](./triton/README.md) | `TritonModelRuntime`, which calls a model of a Triton server. |
