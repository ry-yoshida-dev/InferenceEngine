# InferenceEngine

## Overview

`inference_engine` exports PyTorch models to ONNX and runs models with PyTorch, ONNX Runtime or a Triton server. It holds the part of inference that does not depend on the task: which framework runs a model (`RuntimeKind`), on which device (`Device`) and in which floating-point type (`Precision`), the runtimes executing it, and the export. Task packages such as [OpenVocabularyClassification](https://github.com/ry-yoshida-dev/OpenVocabularyClassification), [OpenVocabularyDetector](https://github.com/ry-yoshida-dev/OpenVocabularyDetector) and [OpenVocabularySegmentation](https://github.com/ry-yoshida-dev/OpenVocabularySegmentation) keep their own pre-processing and post-processing and share these instead of defining their own.

A `ModelRuntime` runs one model that takes and returns named arrays, so the same task code drives a PyTorch module, an ONNX model or a model on a Triton server. `run_tensors` takes and returns tensors instead, on the runtime's `tensor_device`, so features passed from one model to the next are not copied to the CPU: a `TorchModelRuntime` keeps them on its device, an `OnnxModelRuntime` binds them in place with ONNX Runtime IOBinding and returns outputs on the GPU of a CUDA or TensorRT session (DLPack, verified with ONNX Runtime 1.32), and a `TritonModelRuntime` copies them through NumPy and returns CPU tensors. Callers needing CPU outputs call `.cpu()`:

| Runtime | Framework | Devices | Precisions |
| ------- | --------- | ------- | ---------- |
| `TorchDevicePlacement` | PyTorch (places models and tensors) | CPU, CUDA, MPS | float32, float16 (GPU only), bfloat16 |
| `TorchModelRuntime` | PyTorch module as a `ModelRuntime` | as `TorchDevicePlacement` | as `TorchDevicePlacement` |
| `OnnxModelRuntime` | ONNX Runtime | CPU, CUDA, TensorRT, Core ML | fixed by the exported model |
| `TritonModelRuntime` | Triton Inference Server, over HTTP or gRPC | those of the server (GPU, CPU, TensorRT) | fixed by the served model, or by its TensorRT engine |

Pipelines around a model share [tensors/](src/inference_engine/tensors/README.md): uploads that do not wait for the device (`HostUploader`, `DeviceConstant`) and the grouping of packed rows, such as the detections of each image (`TensorRowGroups`, the counterpart of `RowGroups` in [ArrayUtility](https://github.com/ry-yoshida-dev/ArrayUtility)).

## Installation

Own dependencies such as `array-utility` come from the ry-yoshida-dev package index; add `--extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/` to every command:

```bash
uv pip install .
uv pip install ".[onnx]"  # ONNX export and ONNX Runtime; use onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT
uv pip install ".[triton]"  # Triton Inference Server client (HTTP and gRPC)
```

## Usage

```python
from inference_engine import Device, OnnxExporter, OnnxModelRuntime, Precision, TorchDevicePlacement, TorchModelRuntime

torch_model = TorchModelRuntime(
    encoder, TorchDevicePlacement(Device.AUTO, Precision.FLOAT32), ("pixel_values",), ("embeddings",)
)
OnnxExporter().export(encoder, {"pixel_values": example_pixels}, ("embeddings",), {"pixel_values": {0: "batch"}}, path)
onnx_model = OnnxModelRuntime(path, Device.AUTO)

inputs = {"pixel_values": pixel_values}
torch_model.run(inputs)["embeddings"]  # same values as
onnx_model.run(inputs)["embeddings"]
```

A task package describes its checkpoint as an `OnnxCheckpointSource`, and `OnnxExportSettings` exports it as ONNX files or a Triton model repository, with a manifest inheriting `ExportManifest` (see [export/onnx/](src/inference_engine/export/onnx/README.md)). `RuntimeSettings.open_model` opens the models again, so switching between ONNX Runtime and Triton needs no task code. Task settings hold `RuntimeSettings` (device, precision, batch size, runtime, ONNX Runtime options, Triton server) in an `execution` section, which validates those fields alike for every task.

ONNX Runtime is configured by intent in `onnx_runtime` (`OnnxRuntimeOptions`): an `accelerator` (`auto` follows the device), from which the provider chain is derived, and the options of each provider, e.g. FP16 kernels and the engine cache of TensorRT. Every field builds from a Hydra YAML section with `DataclassInitializer` (see [onnx_runtime/](src/inference_engine/runtimes/onnx/options/README.md)):

```yaml
device: cuda
runtime: onnx
onnx_runtime:
  accelerator: tensorrt  # TensorRT, then CUDA, then CPU
  tensorrt:
    is_fp16_enabled: true
    engine_cache_directory: /var/cache/trt/engines
```

Breaking changes and their migration are listed in [CHANGELOG.md](CHANGELOG.md).

To serve the model with Triton by hand, export it into a model repository, start the server on that directory, and connect:

```python
from inference_engine import TritonModelRuntime, TritonModelConfig, TritonModelRepository, TritonProtocol

repository = TritonModelRepository(Path("model_repository"))
OnnxExporter().export(
    encoder,
    {"pixel_values": example_pixels},
    ("embeddings",),
    {"pixel_values": {0: "batch"}},
    repository.add_model("image_encoder", TritonModelConfig()),
)
# docker run --gpus all -p 8000:8000 -p 8001:8001 -v $PWD/model_repository:/models \
#     nvcr.io/nvidia/tritonserver:<version>-py3 tritonserver --model-repository=/models
triton_model = TritonModelRuntime("localhost:8001", "image_encoder", TritonProtocol.GRPC)
triton_model.run(inputs)["embeddings"]
```

Tests of code reaching Triton need no server: `inference_engine.testing.InProcessTritonServer` serves a model repository with ONNX Runtime through a stand-in for `tritonclient` (see [testing/](src/inference_engine/testing/README.md)).
