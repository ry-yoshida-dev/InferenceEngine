# graph_runtimes

## Overview

Implementations of `GraphRuntime`, each running a model graph of named arrays with one framework.

## Components

| Component | Description |
| --------- | ----------- |
| [pytorch.py](./pytorch.py) | `TorchGraphRuntime`: a PyTorch module taking keyword tensors, on the device and precision of a `TorchRuntime`; `run_tensors` keeps them on that device. |
| [onnx.py](./onnx.py) | `OnnxGraphRuntime`: an ONNX graph in ONNX Runtime, on the providers and provider options an `OnnxRuntimeOptions` derives for a `Device`, refusing providers ONNX Runtime fails to create; reports the element type of every input and output and the options every provider applies, and `run_tensors` binds tensors in place with IOBinding, keeping them on the GPU of a CUDA or TensorRT session. |
| [triton.py](./triton.py) | `TritonGraphRuntime`: a model served by a Triton Inference Server, over HTTP or gRPC; `run_tensors` returns CPU tensors. |

## Examples

```python
graph = OnnxGraphRuntime(Path("image_encoder.onnx"), Device.AUTO)
tensorrt_graph = OnnxGraphRuntime(
    Path("image_encoder.onnx"),
    Device.CUDA,
    OnnxRuntimeOptions(accelerator=OnnxAccelerator.TENSORRT, tensorrt=TensorRTOptions(is_fp16_enabled=True)),
)
embeddings = graph.run(graph.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
gpu_embeddings = graph.run_tensors({"pixel_values": pixel_values})["embeddings"]  # on graph.tensor_device

remote = TritonGraphRuntime("localhost:8001", "image_encoder", TritonProtocol.GRPC)
embeddings = remote.run(remote.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
```
