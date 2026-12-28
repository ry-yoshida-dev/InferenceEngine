# cuda

## Overview

The options of the CUDA provider of ONNX Runtime, in its option names and value spellings.

## Components

| Component | Description |
| --------- | ----------- |
| [options.py](./options.py) | `CudaOptions`: memory limit and arena growth, cuDNN convolution search and TF32. |
| [arena_extend_strategy.py](./arena_extend_strategy.py) | `CudaArenaExtendStrategy`: how the CUDA memory arena grows. |
| [convolution_algorithm_search.py](./convolution_algorithm_search.py) | `CudnnConvolutionAlgorithmSearch`: how cuDNN convolution algorithms are picked. |

## Examples

```python
OnnxRuntimeOptions(cuda=CudaOptions(is_tf32_enabled=False))
```
