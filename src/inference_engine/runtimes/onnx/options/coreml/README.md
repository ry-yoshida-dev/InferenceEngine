# coreml

## Overview

The options of the Core ML provider of ONNX Runtime, in its option names and value spellings.

## Components

| Component | Description |
| --------- | ----------- |
| [options.py](./options.py) | `CoreMLOptions`: compute units, model format, specialization strategy, GPU accumulation precision, model cache and fixed batch size. |
| [compute_units.py](./compute_units.py) | `CoreMLComputeUnits`: hardware Core ML may run on. |
| [model_format.py](./model_format.py) | `CoreMLModelFormat`: ML Program or Neural Network. |
| [specialization_strategy.py](./specialization_strategy.py) | `CoreMLSpecializationStrategy`: default or fast-prediction specialization. |

## Examples

```python
OnnxRuntimeOptions(coreml=CoreMLOptions(compute_units=CoreMLComputeUnits.ALL))
# Persons per frame change: every call takes 16, so Core ML never prepares for another shape.
OnnxRuntimeOptions(accelerator=OnnxAccelerator.COREML, coreml=CoreMLOptions(fixed_batch_size=16))
```
