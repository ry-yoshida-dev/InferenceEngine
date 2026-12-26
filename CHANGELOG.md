# Changelog

## 0.1.0

### Changed

- ONNX Runtime is configured by intent instead of by a provider list. `RuntimeSettings.onnx_providers` and `ExportedGraphOptions.onnx_providers` (`tuple[OnnxExecutionProvider, ...]`) are replaced by `onnx_runtime: OnnxRuntimeOptions`, which holds an `OnnxAccelerator` (`auto`, `tensorrt`, `cuda`, `coreml` or `cpu`) and the options of the TensorRT, CUDA and Core ML providers (`TensorRTOptions`, `CudaOptions`, `CoreMLOptions`). The provider chain is derived from the accelerator and the device: TensorRT, CUDA, CPU for `tensorrt`; CUDA, CPU for `cuda`; Core ML, CPU for `coreml`; the CPU for `cpu`; and for `auto` what an empty `onnx_providers` chose before. With `runtime: onnx`, an accelerator that does not suit `device` (e.g. `tensorrt` on `cpu`) is a `ValueError`.
- Sessions receive the provider options, and the TensorRT and CUDA providers run on the current CUDA device of PyTorch.
- `OnnxGraphRuntime(model_path, providers)` becomes `OnnxGraphRuntime(model_path, device, options=None)`, and raises `RuntimeError` when ONNX Runtime fails to create a requested provider instead of silently running on the next one.
- The Core ML provider converts graphs into the ML Program format by default (`CoreMLOptions.model_format`), which runs more operators than the Neural Network format ONNX Runtime defaults to.

### Removed

- `OnnxGraphRuntime.on_device(path, device)`: use `OnnxGraphRuntime(path, device)`.
- `OnnxExecutionProvider.for_device(device, available)`: use `OnnxAccelerator.AUTO.providers(device, available)`.

### Added

- `OnnxGraphRuntime.provider_options`: the options every session provider runs with, as ONNX Runtime reports them.

### Migration

| Before | After |
| ------ | ----- |
| `onnx_providers: []` | `onnx_runtime: {accelerator: auto}` (or the full section with every provider option) |
| `onnx_providers=(OnnxExecutionProvider.TENSORRT, OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.TENSORRT)` |
| `onnx_providers=(OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CUDA)` |
| `onnx_providers=(OnnxExecutionProvider.COREML, OnnxExecutionProvider.CPU)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.COREML)` |
| `onnx_providers=(OnnxExecutionProvider.CPU,)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)` |
| `OnnxGraphRuntime(path, (OnnxExecutionProvider.CPU,))` | `OnnxGraphRuntime(path, Device.CPU)` |

Export manifests never recorded providers, since the same graphs run on any provider, so existing exports load unchanged.
