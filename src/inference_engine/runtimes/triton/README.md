# triton

## Overview

Everything specific to the Triton Inference Server: calling a served model, and writing the model repository a server loads ONNX models from.

## Components

| Component | Description |
| --------- | ----------- |
| [model_runtime.py](./model_runtime.py) | `TritonModelRuntime`: a model served by a Triton Inference Server, over HTTP or gRPC; `run_tensors` returns CPU tensors. |
| [protocol.py](./protocol.py) | `TritonProtocol`: `http` or `grpc`, the protocol of a Triton client. |
| [model_repository.py](./model_repository.py) | `TritonModelRepository`: writes the configuration of a model and returns where its ONNX file goes. |
| [model_config.py](./model_config.py) | `TritonModelConfig`: server-side batching, instances and the TensorRT accelerator, rendered as `config.pbtxt`. |
| [instance_kind.py](./instance_kind.py) | `TritonInstanceKind`: GPU, CPU or either, for the instances of a Triton model. |
| [library_types/](./library_types/README.md) | Protocols typing the `tritonclient` objects in use. |

## Examples

```python
repository = TritonModelRepository(Path("model_repository"))
path = repository.add_model("image_encoder", TritonModelConfig(tensorrt_precision=Precision.FLOAT16))
OnnxExporter().export(encoder, {"pixel_values": example_pixels}, ("embeddings",), {"pixel_values": {0: "batch"}}, path)

remote = TritonModelRuntime("localhost:8001", "image_encoder", TritonProtocol.GRPC)
embeddings = remote.run(remote.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
```
