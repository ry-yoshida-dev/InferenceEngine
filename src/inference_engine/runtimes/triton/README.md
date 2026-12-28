# triton

## Overview

Calling the models a Triton Inference Server serves; [export/onnx/targets/triton/](../../export/onnx/targets/triton/README.md) writes the model repository the server loads them from.

## Components

| Component | Description |
| --------- | ----------- |
| [model_runtime.py](./model_runtime.py) | `TritonModelRuntime`: a model served by a Triton Inference Server, over HTTP or gRPC; `run_tensors` returns CPU tensors. |
| [protocol.py](./protocol.py) | `TritonProtocol`: `http` or `grpc`, the protocol of a Triton client. |
| [library_types/](./library_types/README.md) | Protocols typing the `tritonclient` objects in use. |

## Examples

```python
remote = TritonModelRuntime("localhost:8001", "image_encoder", TritonProtocol.GRPC)
embeddings = remote.run(remote.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
```
