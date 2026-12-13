# graph_runtimes

## Overview

Implementations of `GraphRuntime`, each running a model graph of named arrays with one framework.

## Components

| Component | Description |
| --------- | ----------- |
| [pytorch.py](./pytorch.py) | `TorchGraphRuntime`: a PyTorch module taking keyword tensors, on the device and precision of a `TorchRuntime`. |
| [onnx.py](./onnx.py) | `OnnxGraphRuntime`: an ONNX graph in ONNX Runtime, on execution providers chosen directly or from a `Device`; reports the element type of every input and output. |
| [triton.py](./triton.py) | `TritonGraphRuntime`: a model served by a Triton Inference Server, over HTTP or gRPC. |

## Examples

```python
graph = OnnxGraphRuntime.on_device(Path("image_encoder.onnx"), Device.AUTO)
embeddings = graph.run(graph.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]

remote = TritonGraphRuntime("localhost:8001", "image_encoder", TritonProtocol.GRPC)
embeddings = remote.run(remote.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
```
