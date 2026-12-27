# targets

## Overview

Where the models of an export to ONNX go, one file per `OnnxExportTarget`.

## Components

| Component | Description |
| --------- | ----------- |
| [file.py](./file.py) | `OnnxFileTarget`: `<role>.onnx` files in one directory, for ONNX Runtime. |
| [triton_repository.py](./triton_repository.py) | `TritonRepositoryTarget`: `<prefix>_<role>` models of a Triton model repository. |
