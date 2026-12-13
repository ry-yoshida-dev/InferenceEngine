# InferenceEngine

## Overview

`inference_engine` holds the part of inference that does not depend on the task: which framework runs a model (`RuntimeKind`), on which device (`Device`) and in which floating-point type (`Precision`), the runtimes executing it, and the export from PyTorch to ONNX. Task packages such as [OpenVocabularyClassification](https://github.com/ry-yoshida-dev/OpenVocabularyClassification), [OpenVocabularyDetector](https://github.com/ry-yoshida-dev/OpenVocabularyDetector) and [OpenVocabularySegmentation](https://github.com/ry-yoshida-dev/OpenVocabularySegmentation) keep their own pre-processing and post-processing and share these instead of defining their own.

A `GraphRuntime` runs one model graph that takes and returns named arrays, so the same task code drives a PyTorch module or an ONNX graph:

| Runtime | Framework | Devices | Precisions |
| ------- | --------- | ------- | ---------- |
| `TorchRuntime` | PyTorch (places models and tensors) | CPU, CUDA, MPS | float32, float16 (GPU only), bfloat16 |
| `TorchGraphRuntime` | PyTorch module as a `GraphRuntime` | as `TorchRuntime` | as `TorchRuntime` |
| `OnnxGraphRuntime` | ONNX Runtime | CPU, CUDA, TensorRT, Core ML | fixed by the exported graph |

## Installation

```bash
pip install .
pip install ".[onnx]"  # ONNX export and ONNX Runtime; use onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT
```

## Usage

```python
from inference_engine import Device, OnnxExporter, OnnxGraphRuntime, Precision, TorchGraphRuntime, TorchRuntime

torch_graph = TorchGraphRuntime(
    encoder, TorchRuntime(Device.AUTO, Precision.FLOAT32), ("pixel_values",), ("embeddings",)
)
OnnxExporter().export(encoder, {"pixel_values": example_pixels}, ("embeddings",), {"pixel_values": {0: "batch"}}, path)
onnx_graph = OnnxGraphRuntime.on_device(path, Device.AUTO)

inputs = {"pixel_values": pixel_values}
torch_graph.run(inputs)["embeddings"]  # same values as
onnx_graph.run(inputs)["embeddings"]
```
