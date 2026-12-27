# options

## Overview

Options choosing which framework runs a model, on which device and in which floating-point type.

## Components

| Component | Description |
| --------- | ----------- |
| [device.py](./device.py) | `Device`: `auto`, `cpu`, `cuda` or `mps`. |
| [precision.py](./precision.py) | `Precision`: `float32`, `float16` (GPU only) or `bfloat16`. |
| [runtime_kind.py](./runtime_kind.py) | `RuntimeKind`: `pytorch`, `onnx` or `triton`. |

## Examples

```python
Device.CUDA
Precision.BFLOAT16
Precision.FLOAT16.is_cpu_supported  # False
RuntimeKind.ONNX
RuntimeKind.TRITON
```
