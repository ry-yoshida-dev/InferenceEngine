# inference_engine

## Overview

Public package: the options choosing where and how a model runs, the runtimes executing it, and the ONNX export.

## Components

| Component | Description |
| --------- | ----------- |
| [options/](./options/README.md) | `Device`, `Precision`, `RuntimeKind` and `OnnxExecutionProvider`. |
| [runtimes/](./runtimes/README.md) | `TorchRuntime`, which places PyTorch models and inputs on a device and precision. |
| [graph_runtime.py](./graph_runtime.py) | `GraphRuntime`, the base of runtimes executing a graph of named arrays. |
| [graph_runtimes/](./graph_runtimes/README.md) | `TorchGraphRuntime` and `OnnxGraphRuntime`. |
| [onnx_exporter.py](./onnx_exporter.py) | `OnnxExporter`, which saves a PyTorch module as an ONNX graph with dynamic axes. |
| [onnx_protocols/](./onnx_protocols/README.md) | Typed views of the ONNX Runtime objects in use. |
| [array_types.py](./array_types.py) | `Array`, the array type graphs take and return. |
