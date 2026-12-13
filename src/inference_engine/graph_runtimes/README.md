# graph_runtimes

## Overview

Implementations of `GraphRuntime`, each running a model graph of named arrays with one framework.

## Components

| Component | Description |
| --------- | ----------- |
| [pytorch.py](./pytorch.py) | `TorchGraphRuntime`: a PyTorch module taking keyword tensors, on the device and precision of a `TorchRuntime`. |
| [onnx.py](./onnx.py) | `OnnxGraphRuntime`: an ONNX graph in ONNX Runtime, on execution providers chosen directly or from a `Device`. |

## Examples

```python
graph = OnnxGraphRuntime.on_device(Path("image_encoder.onnx"), Device.AUTO)
embeddings = graph.run(graph.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
```
