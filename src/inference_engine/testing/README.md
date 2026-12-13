# testing

## Overview

Test doubles for code that runs graphs on remote runtimes, so its tests need no server.

## Components

| Component | Description |
| --------- | ----------- |
| [in_process_triton_server.py](./in_process_triton_server.py) | `InProcessTritonServer`: serves the ONNX models of a Triton model repository in-process with ONNX Runtime, through a stand-in for `tritonclient.http` or `tritonclient.grpc`. |
| [in_process_infer_input.py](./in_process_infer_input.py) | `InProcessInferInput`: input tensor of a request, declared like `tritonclient`'s `InferInput`. |
| [in_process_infer_result.py](./in_process_infer_result.py) | `InProcessInferResult`: response, read like `tritonclient`'s `InferResult`. |

## Usage

Requires the `onnx` extra.

```python
import sys

from inference_engine import TritonGraphRuntime, TritonProtocol
from inference_engine.testing import InProcessTritonServer

server = InProcessTritonServer(repository, TritonProtocol.HTTP, "localhost:8000")
monkeypatch.setitem(sys.modules, TritonProtocol.HTTP.client_module, server.client_module())
graph = TritonGraphRuntime(
    "localhost:8000", "clip_image_encoder"
)  # runs model_repository/clip_image_encoder/1/model.onnx
```
