# tests

## Overview

Unit tests that run on the CPU without model weights or a server; the ONNX tests export a small module, and the Triton tests serve it from a model repository with `InProcessTritonServer`.

## Components

| Component | Description |
| --------- | ----------- |
| [test_torch_runtime.py](./test_torch_runtime.py) | `TorchRuntime` device resolution, dtype, precision checks and model preparation. |
| [test_precision.py](./test_precision.py) | `Precision` CPU support and parsing by value. |
| [test_graph_runtimes.py](./test_graph_runtimes.py) | `TorchGraphRuntime` and `OnnxGraphRuntime` on one module exported by `OnnxExporter`: input checks, types and matching outputs, and `run_tensors` with and without NumPy; `TritonGraphRuntime` against `InProcessTritonServer` serving the same graph over HTTP and gRPC, the requests that server rejects, and the calls it makes against the installed `tritonclient`. |
| [test_graph_exports.py](./test_graph_exports.py) | Export targets naming graph files and Triton models by role, `ExportedGraphOptions` reopening them, `RuntimeSettings` validating runtime fields and opening graphs with its runtime, and `ExportManifestFile` reading, writing and checking manifests. |
| [test_triton_repository.py](./test_triton_repository.py) | `TritonModelRepository` layout and `TritonModelConfig`, parsed with Triton's protobuf definition. |
| [test_onnx_execution_provider.py](./test_onnx_execution_provider.py) | Providers chosen for each `Device`. |
