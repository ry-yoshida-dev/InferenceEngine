# runtimes

## Overview

How a model's forward pass is executed, one runtime per inference framework. Pre-processing and post-processing are
not part of a runtime; they stay with the package that knows the task.

## Components

| Component | Description |
| --------- | ----------- |
| [pytorch.py](./pytorch.py) | `TorchRuntime`: resolves `Device` to a `torch.device`, maps `Precision` to a dtype, and prepares models and inputs. |

## Examples

```python
runtime = TorchRuntime(Device.AUTO, Precision.BFLOAT16)
runtime.prepare_model(model)
pixel_values = runtime.to_model_input(pixel_values)
input_ids = runtime.to_device(input_ids)
```
