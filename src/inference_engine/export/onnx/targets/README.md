# targets

## Overview

Where the models of an export to ONNX go, one implementation of `OnnxExportTarget` per runtime.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx_runtime.py](./onnx_runtime.py) | `OnnxRuntimeTarget`: `<role>.onnx` files in one directory, for ONNX Runtime. |
| [triton/](./triton/README.md) | `TritonTarget`: `<prefix>_<role>` models of a Triton model repository, and the serving options of the models. |
