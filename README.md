# InferenceEngine

## Overview

`inference_engine` holds the part of inference that does not depend on the task: which framework runs a model (`RuntimeKind`), on which device (`Device`) and in which floating-point type (`Precision`), the runtimes executing it, and the export from PyTorch to ONNX. Task packages such as [OpenVocabularyClassification](https://github.com/ry-yoshida-dev/OpenVocabularyClassification), [OpenVocabularyDetector](https://github.com/ry-yoshida-dev/OpenVocabularyDetector) and [OpenVocabularySegmentation](https://github.com/ry-yoshida-dev/OpenVocabularySegmentation) keep their own pre-processing and post-processing and share these instead of defining their own.

A `GraphRuntime` runs one model graph that takes and returns named arrays, so the same task code drives a PyTorch module, an ONNX graph or a model on a Triton server. `run_tensors` takes and returns tensors instead, on the runtime's `tensor_device`, so features passed from one graph to the next are not copied to the CPU: a `TorchGraphRuntime` keeps them on its device, an `OnnxGraphRuntime` binds them in place with ONNX Runtime IOBinding and returns outputs on the GPU of a CUDA or TensorRT session (DLPack, verified with ONNX Runtime 1.32), and a `TritonGraphRuntime` copies them through NumPy and returns CPU tensors. Callers needing CPU outputs call `.cpu()`:

| Runtime | Framework | Devices | Precisions |
| ------- | --------- | ------- | ---------- |
| `TorchRuntime` | PyTorch (places models and tensors) | CPU, CUDA, MPS | float32, float16 (GPU only), bfloat16 |
| `TorchGraphRuntime` | PyTorch module as a `GraphRuntime` | as `TorchRuntime` | as `TorchRuntime` |
| `OnnxGraphRuntime` | ONNX Runtime | CPU, CUDA, TensorRT, Core ML | fixed by the exported graph |
| `TritonGraphRuntime` | Triton Inference Server, over HTTP or gRPC | those of the server (GPU, CPU, TensorRT) | fixed by the served graph, or by its TensorRT engine |

## Installation

```bash
pip install .
pip install ".[onnx]"  # ONNX export and ONNX Runtime; use onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT
pip install ".[triton]"  # Triton Inference Server client (HTTP and gRPC)
```

## Usage

```python
from inference_engine import Device, OnnxExporter, OnnxGraphRuntime, Precision, TorchGraphRuntime, TorchRuntime

torch_graph = TorchGraphRuntime(
    encoder, TorchRuntime(Device.AUTO, Precision.FLOAT32), ("pixel_values",), ("embeddings",)
)
OnnxExporter().export(encoder, {"pixel_values": example_pixels}, ("embeddings",), {"pixel_values": {0: "batch"}}, path)
onnx_graph = OnnxGraphRuntime(path, Device.AUTO)

inputs = {"pixel_values": pixel_values}
torch_graph.run(inputs)["embeddings"]  # same values as
onnx_graph.run(inputs)["embeddings"]
```

Task packages export a model as a few graphs through a `GraphExportTarget` (`OnnxFileTarget` or `TritonRepositoryTarget`), record each graph's name in a manifest (`ExportManifestFile`), and reopen them with `ExportedGraphOptions.open`, so switching between ONNX Runtime and Triton needs no task code. Task settings inherit `RuntimeSettings` (device, precision, runtime, ONNX Runtime options, Triton server), which validates those fields alike for every task and opens a graph of an export with `open_graph`.

ONNX Runtime is configured by intent in `onnx_runtime` (`OnnxRuntimeOptions`): an `accelerator` (`auto` follows the device), from which the provider chain is derived, and the options of each provider, e.g. FP16 kernels and the engine cache of TensorRT. Every field builds from a Hydra YAML section with `DataclassInitializer` (see [onnx_runtime/](src/inference_engine/onnx_runtime/README.md)):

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

To serve the graph with Triton by hand, export it into a model repository, start the server on that directory, and connect:

```python
from inference_engine import TritonGraphRuntime, TritonModelConfig, TritonModelRepository, TritonProtocol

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
triton_graph = TritonGraphRuntime("localhost:8001", "image_encoder", TritonProtocol.GRPC)
triton_graph.run(inputs)["embeddings"]
```

Tests of code reaching Triton need no server: `inference_engine.testing.InProcessTritonServer` serves a model repository with ONNX Runtime through a stand-in for `tritonclient` (see [testing/](src/inference_engine/testing/README.md)).
