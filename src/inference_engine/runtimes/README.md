# runtimes

## Overview

What each framework needs to run a model, one folder per value of `RuntimeKind`. Task packages use the same `GraphRuntime` whichever one is chosen.

## Components

| Component | Description |
| --------- | ----------- |
| [graph_runtime.py](./graph_runtime.py) | `GraphRuntime`, the base of runtimes executing a graph of named arrays. |
| [pytorch/](./pytorch/README.md) | `TorchRuntime`, which places models and inputs on a device and precision, and `TorchGraphRuntime`. |
| [onnx/](./onnx/README.md) | `OnnxExporter`, `OnnxGraphRuntime` and the ONNX Runtime options. |
| [triton/](./triton/README.md) | `TritonGraphRuntime` and the Triton model repository. |
