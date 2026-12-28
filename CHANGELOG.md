# Changelog

## [Unreleased]

## [0.8.0] - 2026-12-29

### Added

- `OnnxModelRuntime` and `TritonModelRuntime` take the integer inputs they refused: `int16`, `uint16`, `uint32` and `uint64` for ONNX, `uint16`, `uint32` and `uint64` for Triton.

### Changed

- **Breaking:** the ONNX and Triton runtimes raise `TypeError` for complex values, and for floating-point values given to an integer input. Imaginary parts and fractions were cut off and NaN became an arbitrary number.
- **Breaking:** `OnnxModelRuntime` raises the error of an execution provider that fails during a run. ONNX Runtime moved the session to the CPU for good, with no more than a printed line.
- **Breaking:** `OnnxModelRuntime` raises `ValueError` naming the file for a file that is no valid ONNX model, and `RuntimeError` when ONNX Runtime cannot load the model otherwise, e.g. without its external weights, instead of ONNX Runtime's own errors, which inherit `Exception` only. The original error is chained.
- **Breaking:** `OnnxModelRuntime` raises `ValueError` for inputs of a shape the model does not take. For models exported with a fixed number of rows, the message points to `batch_size`.
- **Breaking:** an ONNX export raises `ValueError` unless there is one output name for every tensor the module returns. Surplus tensors got names of the exporter, surplus names were dropped.
- **Breaking:** `TritonModelRepository` refuses model names with backslashes or control characters.
- `OnnxCheckpointSource.exported_models` is called before the models are converted, and the record of an earlier export is deleted first, so a failed export leaves no record that describes other files.

### Fixed

- `TorchModelRuntime.run` returns copies on the CPU. Changing an output changed the module or the input of the caller when the module returned one of its buffers or its input.
- `TensorRowGroups.to_row_groups` copies on the CPU too. Changing the offsets afterwards changed the `RowGroups`.
- `TorchDevicePlacement.prepare_model` keeps complex buffers, such as rotary position embeddings, which lost their imaginary part.
- `TorchDevicePlacement.device` names the CUDA device with its index, like `OnnxModelRuntime.tensor_device`. Without it, threads other than the one that loaded the model put the inputs on GPU 0, wherever the model was.
- A model exported again to the same path is no longer run with its old weights from the Core ML model cache. Models exported before this version have to be exported once more, or the cache deleted.
- `TritonModelRuntime` opens a client for every thread, as those of `tritonclient` must not be shared, and returns outputs that can be written to.
- Scalar inputs reach ONNX and Triton models as scalars instead of arrays of one element.

## [0.7.0] - 2026-12-28

### Added

- `CoreMLOptions.fixed_batch_size` runs every Core ML call with the same number of rows, filled up with zeros that are dropped from the outputs. Core ML prepares anew for every input shape, so models whose number of rows changes from call to call, such as pose models taking the persons of a frame, run much faster with it. Off by default.

## [0.6.0] - 2026-12-28

### Changed

- **Breaking:** what was called a manifest is named after what it holds, the exported models. The old names are gone; the JSON files are unchanged, so existing exports load.

| Before | After |
| ------ | ----- |
| `ExportManifest` | `ExportedModels` |
| `ExportManifest.MANIFEST_FILE` | `ExportedModels.FILE_NAME` |
| `ExportManifestFile` | `JsonObject` |
| `OnnxCheckpointSource.manifest` | `OnnxCheckpointSource.exported_models` |
| `OnnxExportTarget.destination(role)`, giving an `OnnxDestination` | `OnnxExportTarget.model_name(role)` and `OnnxExportTarget.prepare_path(role)` |
| `OnnxFileTarget`, `TritonRepositoryTarget` | `OnnxRuntimeTarget`, `TritonTarget` |
| `WidestFloat.of(device)` | `widest_float_dtype(device)` |
| `runtimes.triton.TritonInstanceKind`, `TritonModelConfig`, `TritonModelRepository` | the same names in `export.onnx.targets.triton`, still importable from `inference_engine` |
| `coreml_*` modules of `runtimes.onnx.options` | `runtimes.onnx.options.coreml` |
| `cuda_arena_extend_strategy`, `cudnn_convolution_algorithm_search` of `runtimes.onnx.options` | `runtimes.onnx.options.cuda` |
| `export.manifest`, `export.manifest_file` | `export.models`, `export.json_object` |

### Fixed

- The errors of a missing ONNX Runtime, `onnx` or `tritonclient` name `uv pip install` with the package index, as `pip` can take a package of the same name from PyPI.

### Removed

- **Breaking:** the names kept since 0.3.0: `GraphDestination`, `GraphExportSettings`, `GraphExportTarget`, `GraphExporter`, `GraphRuntime`, `OnnxGraphRuntime`, `TorchGraphRuntime`, `TritonGraphRuntime`, `ExportManifest.recorded_graphs`, `RuntimeSettings.open_graph` and `OnnxCheckpointExporter.export`. The table of 0.3.0 names what replaces them.

## [0.5.0] - 2026-12-28

### Changed

- **Breaking:** classes named after an action or a value are named after what they do. The old names are gone:

| Before | After |
| ------ | ----- |
| `HostUpload` | `HostUploader` |
| `HostDownload` | `HostDownloader` |
| `TorchRuntime` | `TorchDevicePlacement` |
| `TorchModelRuntime(runtime=...)`, `TorchModelRuntime.runtime` | `TorchModelRuntime(placement=...)`, `TorchModelRuntime.placement` |

## [0.4.0] - 2026-12-27

### Added

- `RuntimeSettings.batch_size`, 16 by default. Task settings are to hold `RuntimeSettings` in an `execution` section instead of inheriting it; inheriting still works until every task package has moved.

## [0.3.0] - 2026-12-27

### Added

- `OnnxCheckpointExporter.export_checkpoint`: exports every model of a checkpoint and saves what goes with them and the manifest. A task package describes the checkpoint as an `OnnxCheckpointSource`, whose models are `OnnxModelSource`s, instead of writing these steps itself.
- `ExportManifest.check_runtime`: refuses to load an export with another runtime than it was made for.

### Changed

- What was called a graph is called a model, and the names of the export say ONNX. The former names still work and will be removed once every task package has moved:

| Before | After |
| ------ | ----- |
| `GraphExportSettings` | `OnnxExportSettings` |
| `GraphExporter` | `OnnxCheckpointExporter` |
| `GraphExporter.export(role, module, ...)` | `OnnxCheckpointExporter.export_model(role, OnnxModelSource(...))` |
| `GraphExportTarget`, `GraphDestination` | `OnnxExportTarget`, `OnnxDestination` |
| `GraphRuntime` | `ModelRuntime` |
| `TorchGraphRuntime`, `OnnxGraphRuntime`, `TritonGraphRuntime` | `TorchModelRuntime`, `OnnxModelRuntime`, `TritonModelRuntime` |
| `RuntimeSettings.open_graph` | `RuntimeSettings.open_model` |
| `ExportManifest.recorded_graphs` | `ExportManifest.recorded_models` |

- **Breaking for deep imports:** `graph_exports/` is `export/`, with one folder per format: everything specific to the export to ONNX, `OnnxExporter` included, is in `export/onnx/`. The modules `graph_runtime` are `model_runtime`. Names imported from `inference_engine` itself are unchanged.
- **Breaking:** the constructor of `OnnxCheckpointExporter` takes the export directory first. `OnnxExportSettings.exporter` creates it as before.
- Error messages say model instead of graph.

## [0.2.0] - 2026-12-27

### Added

- `TensorRowGroups`: how the rows of packed tensors are divided into consecutive groups, such as the detections of each image of a batch, on their device. It is `array_utility.RowGroups` in the same terms and converts from and to it; the host waits for the device only where a method says so.
- `HostUpload`: copies of host values to a device that do not wait for the device, staged in pinned memory for CUDA.
- `HostDownload`: copies of several device tensors to the host in one transfer, bit for bit, so the host waits once.
- `GraphExportSettings` and `GraphExporter`: the export of the graphs of a checkpoint as ONNX files or Triton models, chosen by settings that build from a Hydra section, so a task package writes neither twice.
- `is_batched` of `GraphExportTarget.destination`: Triton serves graphs whose first axis is not a batch of requests without batching.
- `RuntimeSettings.check_exportable`: refuses settings that name an export instead of a checkpoint.
- `DeviceConstant`: a constant given as an array or numbers, uploaded once per device and element type.
- `WidestFloat`: the widest floating-point type of a device, `float32` on MPS and `float64` elsewhere.
- `ExportManifest`: the base of the manifest dataclass of a task package. A subclass declares `MANIFEST_FILE`, `EXPORT_KIND`, its fields and `recorded_graphs`; `read`, `write`, the `runtime` field and the checks of the graph names are inherited.
- `ExportManifestFile.build(record_type)`: builds a dataclass from recorded values with `DataclassInitializer`.

### Changed

- `import inference_engine` no longer imports PyTorch: the names that need it are imported on first access, and options, settings and manifests work without it. Every name stays where it was.
- `TorchRuntime.to_model_input` and `to_device`, and the inputs of `TorchGraphRuntime` and `OnnxGraphRuntime.run_tensors`, are uploaded without waiting for the device. A pinned tensor given on CUDA must not be overwritten before the copy has run.
- `TorchRuntime.to_model_input` takes `float64` host tensors on MPS, converting them before the upload.
- `TorchGraphRuntime.run` takes read-only arrays without a warning, and passes a zero-dimensional array on as such.
- A manifest holding a value that belongs to no field is a `ValueError`; it was ignored.
- `OnnxExporter.export` raises a `ValueError` when the module turns an axis of `dynamic_axes` into a constant; it wrote a graph that failed on every other size.
- **Breaking for deep imports:** the folders are grouped by framework into `runtimes/onnx/`, `runtimes/triton/` and `runtimes/pytorch/`. Names imported from `inference_engine` itself are unchanged.
- `dataclass-initializer` and `array-utility` are dependencies.

### Removed

- `ExportedGraphOptions` and `RuntimeSettings.graph_options`, which repeated the fields of `RuntimeSettings`. The configuration layout is unchanged.
- The accessors `string`, `integer`, `number`, `enum` and `has` of `ExportManifestFile`, and its `write`, `require_graphs` and `TRITON_REPOSITORY_DIRECTORY`, which `ExportManifest` replaces. The manifest files themselves are unchanged.

### Migration

| Before | After |
| ------ | ----- |
| `ExportedGraphOptions(...).open(runtime, device, directory, name)` | `RuntimeSettings(runtime=runtime, device=device, ...).open_graph(directory, name)` |
| A manifest dataclass with its own `runtime`, `read` and `write`, calling `ExportManifestFile.require_graphs` | `class Manifest(ExportManifest)` with `EXPORT_KIND` and `recorded_graphs` |
| `inference_engine.onnx_runtime`, `.runtimes`, `.graph_runtime`, `.graph_runtimes`, `.triton_repository`, `.onnx_exporter`; `RuntimeSettings` in `.graph_exports`; Triton enums in `.options` | import the names from `inference_engine` |
| `ExportManifestFile.TRITON_REPOSITORY_DIRECTORY` | `ExportManifest.TRITON_REPOSITORY_DIRECTORY` |
| `Configuration(size=file.integer("size"), ...)` | `file.build(Configuration)` |

## 0.1.0

### Changed

- ONNX Runtime is configured by intent instead of by a provider list. `RuntimeSettings.onnx_providers` and `ExportedGraphOptions.onnx_providers` (`tuple[OnnxExecutionProvider, ...]`) are replaced by `onnx_runtime: OnnxRuntimeOptions`, which holds an `OnnxAccelerator` (`auto`, `tensorrt`, `cuda`, `coreml` or `cpu`) and the options of the TensorRT, CUDA and Core ML providers (`TensorRTOptions`, `CudaOptions`, `CoreMLOptions`). The provider chain is derived from the accelerator and the device: TensorRT, CUDA, CPU for `tensorrt`; CUDA, CPU for `cuda`; Core ML, CPU for `coreml`; the CPU for `cpu`; and for `auto` what an empty `onnx_providers` chose before. With `runtime: onnx`, an accelerator that does not suit `device` (e.g. `tensorrt` on `cpu`) is a `ValueError`.
- Sessions receive the provider options, and the TensorRT and CUDA providers run on the current CUDA device of PyTorch.
- `OnnxGraphRuntime(model_path, providers)` becomes `OnnxGraphRuntime(model_path, device, options=None)`, and raises `RuntimeError` when ONNX Runtime fails to create a requested provider instead of silently running on the next one.
- The Core ML provider converts graphs into the ML Program format by default (`CoreMLOptions.model_format`), which runs more operators than the Neural Network format ONNX Runtime defaults to.

### Removed

- `OnnxGraphRuntime.on_device(path, device)`: use `OnnxGraphRuntime(path, device)`.
- `OnnxExecutionProvider.for_device(device, available)`: use `OnnxAccelerator.AUTO.providers(device, available)`.

### Added

- `OnnxGraphRuntime.provider_options`: the options every session provider runs with, as ONNX Runtime reports them.

### Migration

| Before | After |
| ------ | ----- |
| `onnx_providers: []` | `onnx_runtime: {accelerator: auto}` (or the full section with every provider option) |
| `onnx_providers=(OnnxExecutionProvider.TENSORRT, OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.TENSORRT)` |
| `onnx_providers=(OnnxExecutionProvider.CUDA, OnnxExecutionProvider.CPU)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CUDA)` |
| `onnx_providers=(OnnxExecutionProvider.COREML, OnnxExecutionProvider.CPU)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.COREML)` |
| `onnx_providers=(OnnxExecutionProvider.CPU,)` | `onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)` |
| `OnnxGraphRuntime(path, (OnnxExecutionProvider.CPU,))` | `OnnxGraphRuntime(path, Device.CPU)` |

Export manifests never recorded providers, since the same graphs run on any provider, so existing exports load unchanged.
