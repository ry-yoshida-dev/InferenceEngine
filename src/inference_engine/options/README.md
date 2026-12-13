# options

## Overview

Options choosing which framework runs a model, on which device and in which floating-point type.

## Components

| Component | Description |
| --------- | ----------- |
| [device.py](./device.py) | `Device`: `auto`, `cpu`, `cuda` or `mps`. |
| [precision.py](./precision.py) | `Precision`: `float32`, `float16` (GPU only) or `bfloat16`. |
| [runtime_kind.py](./runtime_kind.py) | `RuntimeKind`: `pytorch` or `onnx`. |
| [onnx_execution_provider.py](./onnx_execution_provider.py) | `OnnxExecutionProvider`: TensorRT, CUDA, Core ML or CPU, and the providers of a `Device`. |

## Examples

```python
Device.CUDA
Precision.BFLOAT16
Precision.FLOAT16.is_cpu_supported  # False
RuntimeKind.ONNX
OnnxExecutionProvider.for_device(Device.CUDA, available)  # (CUDA, CPU)
```
