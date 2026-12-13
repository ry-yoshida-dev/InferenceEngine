# triton_protocols

## Overview

Typed views of the `tritonclient` objects `TritonGraphRuntime` uses, since `tritonclient` ships no type information. The HTTP and gRPC sub-packages offer the same classes, so one set of views serves both.

## Components

| Component | Description |
| --------- | ----------- |
| [client_module.py](./client_module.py) | `TritonClientModule`: `tritonclient.http` or `tritonclient.grpc`, creating clients, inputs and requested outputs. |
| [client.py](./client.py) | `TritonClient`: readiness, metadata and `infer` of a server client. |
| [infer_input.py](./infer_input.py) | `TritonInferInput`: an input tensor filled from NumPy. |
| [infer_result.py](./infer_result.py) | `TritonInferResult`: outputs read as NumPy. |
