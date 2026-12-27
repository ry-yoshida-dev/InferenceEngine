# pytorch

## Overview

Everything specific to PyTorch: placing models and inputs on a device and precision, and running a module on named arrays. Pre-processing and post-processing stay with the package that knows the task.

## Components

| Component | Description |
| --------- | ----------- |
| [device_placement.py](./device_placement.py) | `TorchDevicePlacement`: resolves `Device` to a `torch.device`, maps `Precision` to a dtype, and prepares models and inputs. |
| [model_runtime.py](./model_runtime.py) | `TorchModelRuntime`: a PyTorch module taking keyword tensors, on the device and precision of a `TorchDevicePlacement`; `run_tensors` keeps them on that device. |

## Examples

```python
placement = TorchDevicePlacement(Device.AUTO, Precision.BFLOAT16)
placement.prepare_model(model)
pixel_values = placement.to_model_input(pixel_values)
input_ids = placement.to_device(input_ids)
```
