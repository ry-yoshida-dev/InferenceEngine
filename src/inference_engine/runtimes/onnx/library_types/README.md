# library_types

## Overview

Protocols typing the ONNX Runtime objects `OnnxModelRuntime` uses, since ONNX Runtime ships no type information.

## Components

| Component | Description |
| --------- | ----------- |
| [session.py](./session.py) | `OnnxSession`: inputs, outputs, providers and their options, `run`, and runs on an IOBinding. |
| [node_arg.py](./node_arg.py) | `OnnxNodeArg`: name and element type of a model input or output. |
| [io_binding.py](./io_binding.py) | `OnnxIOBinding`: inputs bound to caller memory and outputs allocated by ONNX Runtime on a device. |
| [value.py](./value.py) | `OnnxValue`: an output of a bound run, exported through DLPack. |
