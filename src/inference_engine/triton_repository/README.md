# triton_repository

## Overview

Writes the model repository a Triton Inference Server loads ONNX graphs from: one directory per model with its `config.pbtxt` and a version directory holding `model.onnx`.

## Components

| Component | Description |
| --------- | ----------- |
| [model_repository.py](./model_repository.py) | `TritonModelRepository`: writes the configuration of a model and returns where its graph goes. |
| [model_config.py](./model_config.py) | `TritonModelConfig`: server-side batching, instances and the TensorRT accelerator, rendered as `config.pbtxt`. |

## Examples

```python
repository = TritonModelRepository(Path("model_repository"))
path = repository.add_model("image_encoder", TritonModelConfig(tensorrt_precision=Precision.FLOAT16))
OnnxExporter().export(encoder, {"pixel_values": example_pixels}, ("embeddings",), {"pixel_values": {0: "batch"}}, path)
```
