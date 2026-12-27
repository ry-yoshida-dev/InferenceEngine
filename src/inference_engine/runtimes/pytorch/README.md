# pytorch

## Overview

Everything specific to PyTorch: placing models and inputs on a device and precision, and running a module as a graph of named arrays. Pre-processing and post-processing stay with the package that knows the task.

## Components

| Component | Description |
| --------- | ----------- |
| [device_placement.py](./device_placement.py) | `TorchRuntime`: resolves `Device` to a `torch.device`, maps `Precision` to a dtype, and prepares models and inputs. |
| [graph_runtime.py](./graph_runtime.py) | `TorchGraphRuntime`: a PyTorch module taking keyword tensors, on the device and precision of a `TorchRuntime`; `run_tensors` keeps them on that device. |

## Examples

```python
runtime = TorchRuntime(Device.AUTO, Precision.BFLOAT16)
runtime.prepare_model(model)
pixel_values = runtime.to_model_input(pixel_values)
input_ids = runtime.to_device(input_ids)
```
