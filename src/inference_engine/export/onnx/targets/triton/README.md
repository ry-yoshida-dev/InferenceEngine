# triton

## Overview

The export of ONNX models for a Triton Inference Server: a model repository, the directory the server loads its models from, with the serving options of every model. [runtimes/triton/](../../../../runtimes/triton/README.md) calls the served models.

## Components

| Component | Description |
| --------- | ----------- |
| [target.py](./target.py) | `TritonTarget`: names the models `<prefix>_<role>` and adds them to a repository. |
| [model_repository.py](./model_repository.py) | `TritonModelRepository`: writes the configuration of a model and returns where its ONNX file goes. |
| [model_config.py](./model_config.py) | `TritonModelConfig`: server-side batching, instances and the TensorRT accelerator, rendered as `config.pbtxt`. |
| [instance_kind.py](./instance_kind.py) | `TritonInstanceKind`: GPU, CPU or either, for the instances of a Triton model. |

## Examples

```python
repository = TritonModelRepository(Path("model_repository"))
path = repository.add_model("image_encoder", TritonModelConfig(tensorrt_precision=Precision.FLOAT16))
OnnxExporter().export(encoder, {"pixel_values": example_pixels}, ("embeddings",), {"pixel_values": {0: "batch"}}, path)
```
