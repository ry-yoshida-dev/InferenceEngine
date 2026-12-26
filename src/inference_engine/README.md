# inference_engine

## Overview

Public package: the options choosing where and how a model runs, the runtimes executing it, the ONNX export, the Triton model repository, and the targets and options that export and reopen the graphs of a model.

## Components

| Component | Description |
| --------- | ----------- |
| [options/](./options/README.md) | `Device`, `Precision`, `RuntimeKind`, `TritonProtocol` and `TritonInstanceKind`. |
| [onnx_runtime/](./onnx_runtime/README.md) | `OnnxAccelerator`, `OnnxExecutionProvider` and `OnnxRuntimeOptions`: the ONNX Runtime accelerator, its provider chain and the TensorRT, CUDA and Core ML provider options. |
| [runtimes/](./runtimes/README.md) | `TorchRuntime`, which places PyTorch models and inputs on a device and precision. |
| [graph_runtime.py](./graph_runtime.py) | `GraphRuntime`, the base of runtimes executing a graph of named arrays. |
| [graph_runtimes/](./graph_runtimes/README.md) | `TorchGraphRuntime`, `OnnxGraphRuntime` and `TritonGraphRuntime`. |
| [onnx_exporter.py](./onnx_exporter.py) | `OnnxExporter`, which saves a PyTorch module as an ONNX graph with dynamic axes. |
| [onnx_protocols/](./onnx_protocols/README.md) | Typed views of the ONNX Runtime objects in use. |
| [graph_exports/](./graph_exports/README.md) | Export targets (ONNX files or a Triton repository) and `ExportedGraphOptions`, which opens exported graphs again. |
| [triton_repository/](./triton_repository/README.md) | `TritonModelRepository` and `TritonModelConfig`, which lay out ONNX graphs for a Triton server. |
| [triton_protocols/](./triton_protocols/README.md) | Typed views of the `tritonclient` objects in use. |
| [testing/](./testing/README.md) | `InProcessTritonServer`, which serves a Triton model repository in-process for tests. |
| [array_types.py](./array_types.py) | `Array`, the array type graphs take and return. |
