# onnx_runtime

## Overview

How ONNX Runtime runs exported graphs: `OnnxRuntimeOptions` holds the `OnnxAccelerator`, from which the provider chain of a session is derived for a `Device`, and the options of each provider in that chain, written in the exact option names and value spellings of ONNX Runtime 1.32. Every field is a type `DataclassInitializer` builds, so a Hydra YAML section configures it.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx_accelerator.py](./onnx_accelerator.py) | `OnnxAccelerator`: `auto`, `tensorrt`, `cuda`, `coreml` or `cpu`, the devices each suits, and the provider chain derived from it. |
| [onnx_execution_provider.py](./onnx_execution_provider.py) | `OnnxExecutionProvider`: the ONNX Runtime providers of a derived chain (TensorRT, CUDA, Core ML, CPU). |
| [onnx_runtime_options.py](./onnx_runtime_options.py) | `OnnxRuntimeOptions`: accelerator and per-provider options, turned into the `providers` argument of an ONNX Runtime session. |
| [tensorrt_options.py](./tensorrt_options.py) | `TensorRTOptions`: FP16 and BF16 kernels, engine and timing caches, workspace and builder optimization level. |
| [cuda_options.py](./cuda_options.py) | `CudaOptions`: memory limit and arena growth, cuDNN convolution search and TF32. |
| [coreml_options.py](./coreml_options.py) | `CoreMLOptions`: compute units, model format, specialization strategy, GPU accumulation precision and model cache. |
| [cuda_arena_extend_strategy.py](./cuda_arena_extend_strategy.py) | `CudaArenaExtendStrategy`: how the CUDA memory arena grows. |
| [cudnn_convolution_algorithm_search.py](./cudnn_convolution_algorithm_search.py) | `CudnnConvolutionAlgorithmSearch`: how cuDNN convolution algorithms are picked. |
| [coreml_compute_units.py](./coreml_compute_units.py) | `CoreMLComputeUnits`: hardware Core ML may run on. |
| [coreml_model_format.py](./coreml_model_format.py) | `CoreMLModelFormat`: ML Program or Neural Network. |
| [coreml_specialization_strategy.py](./coreml_specialization_strategy.py) | `CoreMLSpecializationStrategy`: default or fast-prediction specialization. |

## Examples

```yaml
onnx_runtime:
  accelerator: tensorrt  # auto, tensorrt, cuda, coreml or cpu
  tensorrt:
    is_fp16_enabled: true
    is_bf16_enabled: false
    engine_cache_directory: /var/cache/trt/engines
    timing_cache_directory: /var/cache/trt/timing
    max_workspace_bytes: null
    builder_optimization_level: 3
  cuda:
    memory_limit_bytes: null
    arena_extend_strategy: next_power_of_two
    convolution_algorithm_search: exhaustive
    is_tf32_enabled: true
  coreml:
    compute_units: all
    model_format: ml_program
    specialization_strategy: default
    is_low_precision_gpu_accumulation_allowed: false
    model_cache_directory: null
```

```python
OnnxAccelerator.TENSORRT.providers(Device.CUDA, available)  # (TENSORRT, CUDA, CPU)
OnnxAccelerator.AUTO.providers(Device.MPS, available)  # (COREML, CPU)
OnnxAccelerator.CUDA.check_device(Device.CPU)  # ValueError
OnnxExecutionProvider.TENSORRT.is_cuda  # True

options = DataclassInitializer.build(OnnxRuntimeOptions, config.onnx_runtime)
options.session_providers(Device.CUDA, OnnxGraphRuntime.available_providers(), device_id=0)
# [("TensorrtExecutionProvider", {"device_id": "0", "trt_fp16_enable": "True", ...}),
#  ("CUDAExecutionProvider", {...}), ("CPUExecutionProvider", {})]
```
