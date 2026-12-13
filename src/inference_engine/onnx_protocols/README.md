# onnx_protocols

## Overview

Typed views of the ONNX Runtime objects `OnnxGraphRuntime` uses, since ONNX Runtime ships no type information.

## Components

| Component | Description |
| --------- | ----------- |
| [session.py](./session.py) | `OnnxSession`: inputs, outputs, providers and `run` of an inference session. |
| [node_arg.py](./node_arg.py) | `OnnxNodeArg`: name and element type of a graph input or output. |
