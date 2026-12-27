# onnx

## Overview

Everything specific to ONNX: exporting a PyTorch module to a graph, and running graphs in ONNX Runtime. The package imports nothing itself, so that the options load without `torch`; every name is also exported by `inference_engine`.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `OnnxExporter`: saves a PyTorch module as an ONNX graph with dynamic axes. |
| [graph_runtime.py](./graph_runtime.py) | `OnnxGraphRuntime`: an ONNX graph in ONNX Runtime, on the providers and provider options an `OnnxRuntimeOptions` derives for a `Device`, refusing providers ONNX Runtime fails to create; reports the element type of every input and output and the options every provider applies, and `run_tensors` binds tensors in place with IOBinding, keeping them on the GPU of a CUDA or TensorRT session. |
| [options/](./options/README.md) | `OnnxRuntimeOptions`: the accelerator, its provider chain and the TensorRT, CUDA and Core ML provider options. |
| [library_types/](./library_types/README.md) | Protocols typing the ONNX Runtime objects in use. |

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
```
