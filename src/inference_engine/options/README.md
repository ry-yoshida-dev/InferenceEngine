# options

## Overview

Options choosing which framework runs a model, on which device and in which floating-point type, and how a Triton server is reached and runs it.

## Components

| Component | Description |
| --------- | ----------- |
| [device.py](./device.py) | `Device`: `auto`, `cpu`, `cuda` or `mps`. |
| [precision.py](./precision.py) | `Precision`: `float32`, `float16` (GPU only) or `bfloat16`. |
| [runtime_kind.py](./runtime_kind.py) | `RuntimeKind`: `pytorch`, `onnx` or `triton`. |
| [triton_protocol.py](./triton_protocol.py) | `TritonProtocol`: `http` or `grpc`, the protocol of a Triton client. |
| [triton_instance_kind.py](./triton_instance_kind.py) | `TritonInstanceKind`: GPU, CPU or either, for the instances of a Triton model. |

## Examples

```python
Device.CUDA
Precision.BFLOAT16
Precision.FLOAT16.is_cpu_supported  # False
RuntimeKind.ONNX
RuntimeKind.TRITON
TritonProtocol.GRPC.client_module  # "tritonclient.grpc"
```
