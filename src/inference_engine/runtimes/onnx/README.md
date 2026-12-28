# onnx

## Overview

Everything specific to ONNX Runtime, which runs ONNX models in-process; [export/onnx/](../../export/onnx/README.md) writes them. The package imports nothing itself, so that the options load without `torch`; every name is also exported by `inference_engine`.

## Components

| Component | Description |
| --------- | ----------- |
| [model_runtime.py](./model_runtime.py) | `OnnxModelRuntime`: an ONNX model in ONNX Runtime, on the providers and provider options an `OnnxRuntimeOptions` derives for a `Device`, refusing providers ONNX Runtime fails to create; reports the element type of every input and output and the options every provider applies, and `run_tensors` binds tensors in place with IOBinding, keeping them on the GPU of a CUDA or TensorRT session. |
| [fixed_batch.py](./fixed_batch.py) | `FixedBatch`: runs a model on any number of rows in calls of one batch size, which Core ML needs to be fast when that number changes. |
| [options/](./options/README.md) | `OnnxRuntimeOptions`: the accelerator, its provider chain and the TensorRT, CUDA and Core ML provider options. |
| [library_types/](./library_types/README.md) | Protocols typing the ONNX Runtime objects in use. |

## Examples

```python
model = OnnxModelRuntime(Path("image_encoder.onnx"), Device.AUTO)
tensorrt_model = OnnxModelRuntime(
    Path("image_encoder.onnx"),
    Device.CUDA,
    OnnxRuntimeOptions(accelerator=OnnxAccelerator.TENSORRT, tensorrt=TensorRTOptions(is_fp16_enabled=True)),
)
embeddings = model.run(model.select_inputs(image_processor(images, return_tensors="np")))["embeddings"]
gpu_embeddings = model.run_tensors({"pixel_values": pixel_values})["embeddings"]  # on model.tensor_device
```
