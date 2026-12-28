# tests

## Overview

Unit tests that run on the CPU without model weights or a server; the ONNX tests export a small module, and the Triton tests serve it from a model repository with `InProcessTritonServer`. Tests that need CUDA or MPS are skipped without it.

## Components

| Component | Description |
| --------- | ----------- |
| [test_lazy_imports.py](./test_lazy_imports.py) | Importing the package, its options and settings built from YAML loads none of PyTorch, ONNX Runtime and `tritonclient`, and every public name resolves. |
| [test_torch_device_placement.py](./test_torch_device_placement.py) | `TorchDevicePlacement` device resolution, dtype, precision checks and model preparation. |
| [test_precision.py](./test_precision.py) | `Precision` CPU support and parsing by value. |
| [test_model_runtimes.py](./test_model_runtimes.py) | `TorchModelRuntime` and `OnnxModelRuntime` on one module exported by `OnnxExporter`: input checks, types and matching outputs, `run_tensors` matching the module, and `tensor_device`; `TritonModelRuntime` against `InProcessTritonServer` serving the same model over HTTP and gRPC, the requests that server rejects, and the calls it makes against the installed `tritonclient`. |
| [test_onnx_tensor_binding.py](./test_onnx_tensor_binding.py) | `OnnxModelRuntime.run_tensors` on IOBinding with a model built in the test: outputs equal to `run`, element type conversion, non-contiguous, bfloat16 and empty inputs, outputs whose length depends on the values, outputs owning their memory, no NumPy on the way, and the error without DLPack; CUDA and TensorRT sessions when available. |
| [test_onnx_export.py](./test_onnx_export.py) | `OnnxExportSettings` and its exporter writing a whole checkpoint, naming ONNX files and Triton models by role, and `RuntimeSettings` validating runtime fields (precision, accelerator against the device) and opening models with its runtime. |
| [test_exported_models.py](./test_exported_models.py) | `ExportedModels` round trips, earlier exports, and the errors of missing, mistyped, unknown and refused values; nested objects built with `JsonObject`. |
| [test_tensors.py](./test_tensors.py) | `HostUploader`, `DeviceConstant` and `widest_float_dtype` on every available device: sources overwritten while the copy runs, read-only and strided arrays, type conversion, inference mode and gradients. |
| [test_tensor_row_groups.py](./test_tensor_row_groups.py) | `TensorRowGroups` against `RowGroups` on every available device. |
| [devices.py](./devices.py) | Device types as test parameters, skipped where unavailable. |
| [test_triton_repository.py](./test_triton_repository.py) | `TritonModelRepository` layout and `TritonModelConfig`, parsed with Triton's protobuf definition. |
| [test_onnx_accelerator.py](./test_onnx_accelerator.py) | The provider chain of every `OnnxAccelerator` on every `Device`, the device conflicts and missing providers it refuses, and the providers computing in CUDA memory. |
| [test_fixed_batch.py](./test_fixed_batch.py) | Running any number of rows in calls of one size, alone and in a Core ML session. |
| [test_onnx_runtime_options.py](./test_onnx_runtime_options.py) | `OnnxRuntimeOptions` and the TensorRT, CUDA and Core ML options: the exact ONNX Runtime option dicts, validation, building from YAML with `DataclassInitializer` and Hydra-style overrides, a Core ML session applying them, and providers ONNX Runtime fails to create. |
