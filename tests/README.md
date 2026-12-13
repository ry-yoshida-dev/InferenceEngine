# tests

## Overview

Unit tests that run on the CPU without model weights; the ONNX tests export a small module.

## Components

| Component | Description |
| --------- | ----------- |
| [test_torch_runtime.py](./test_torch_runtime.py) | `TorchRuntime` device resolution, dtype, precision checks and model preparation. |
| [test_precision.py](./test_precision.py) | `Precision` CPU support and parsing by value. |
| [test_graph_runtimes.py](./test_graph_runtimes.py) | `TorchGraphRuntime` and `OnnxGraphRuntime` on one module exported by `OnnxExporter`: input checks, types and matching outputs. |
| [test_onnx_execution_provider.py](./test_onnx_execution_provider.py) | Providers chosen for each `Device`. |
