from collections.abc import Mapping, Sequence
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import ClassVar, cast

import numpy as np
import torch
from torch.utils.dlpack import from_dlpack

from ...array_types import Array
from ...options import Device
from ...tensors import HostUploader
from ..model_runtime import ModelRuntime
from .fixed_batch import FixedBatch
from .library_types import OnnxIOBinding, OnnxNodeArg, OnnxSession, OnnxSessionOptions, OnnxValue
from .options import OnnxExecutionProvider, OnnxRuntimeOptions


class OnnxModelRuntime(ModelRuntime):
    """
    Runs an ONNX model in-process with ONNX Runtime.

    Inputs are converted to the element type each model input declares, so callers pass what their pre-processing
    produces. ONNX Runtime is an optional dependency, imported only when a model is opened.

    ``run_tensors`` binds tensors to the session with ONNX Runtime IOBinding on ``tensor_device``, the memory of the
    first session provider: CUDA for TensorRT and CUDA, the CPU otherwise. Outputs are allocated by ONNX Runtime there
    and handed to PyTorch through DLPack, so a GPU pipeline keeps its tensors on the GPU, and outputs of any shape are
    taken without copies.
    """

    ELEMENT_TYPES: ClassVar[dict[str, type[np.generic]]] = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(int16)": np.int16,
        "tensor(int8)": np.int8,
        "tensor(uint64)": np.uint64,
        "tensor(uint32)": np.uint32,
        "tensor(uint16)": np.uint16,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }
    TENSOR_TYPES: ClassVar[dict[type[np.generic], torch.dtype]] = {
        np.float32: torch.float32,
        np.float16: torch.float16,
        np.float64: torch.float64,
        np.int64: torch.int64,
        np.int32: torch.int32,
        np.int16: torch.int16,
        np.int8: torch.int8,
        np.uint64: torch.uint64,
        np.uint32: torch.uint32,
        np.uint16: torch.uint16,
        np.uint8: torch.uint8,
        np.bool_: torch.bool,
    }

    def __init__(self, model_path: Path, device: Device, options: OnnxRuntimeOptions | None = None) -> None:
        """
        Open an inference session on a model, on the providers ``options`` derives for ``device``.

        The TensorRT and CUDA providers run on the current CUDA device of PyTorch, the device ``TorchDevicePlacement``
        places tensors on, so ``run_tensors`` binds the tensors of a PyTorch pipeline without copies.

        Parameters
        ----------
        model_path : Path
            ``.onnx`` file; external weights saved next to it are found by ONNX Runtime.
        device : Device
            Device of the settings, which ``options.accelerator`` must suit.
        options : OnnxRuntimeOptions | None
            Accelerator and provider options; None takes ``OnnxRuntimeOptions()``, whose accelerator follows
            ``device``.

        Raises
        ------
        FileNotFoundError
            If ``model_path`` does not exist.
        ValueError
            If the accelerator cannot run on ``device``, the file is not a valid ONNX model, or
            ``coreml.fixed_batch_size`` applies to a model that takes another number of rows only.
        RuntimeError
            If a derived provider is not offered by the installed ONNX Runtime, or ONNX Runtime could not create it or
            load the model with it, e.g. for missing external weights.
        ModuleNotFoundError
            If ONNX Runtime is not installed.
        TypeError
            If a model input or output has an element type without a NumPy counterpart.
        """
        if not model_path.is_file():
            raise FileNotFoundError(f"no ONNX model at {model_path}")
        runtime_options: OnnxRuntimeOptions = OnnxRuntimeOptions() if options is None else options
        session_providers: list[tuple[str, dict[str, str]]] = runtime_options.session_providers(
            device, self.available_providers(), self._cuda_device_id()
        )
        import onnxruntime

        is_coreml_session: bool = session_providers[0][0] == OnnxExecutionProvider.COREML
        size: int | None = runtime_options.coreml.fixed_batch_size if is_coreml_session else None
        self._fixed_batch: FixedBatch | None = None if size is None else FixedBatch(size)
        session_options: OnnxSessionOptions = cast(OnnxSessionOptions, onnxruntime.SessionOptions())
        if size is not None:
            # Core ML optimizes further for a shape known when the session opens.
            for dimension in self._row_dimensions(model_path, size):
                session_options.add_free_dimension_override_by_name(dimension, size)
        self._session: OnnxSession = self._open_session(model_path, session_options, session_providers)
        created: list[str] = self._session.get_providers()
        failed: list[str] = [name for name, _ in session_providers if name not in created]
        if failed:
            # ONNX Runtime only logs a warning when a provider fails to load, e.g. for missing CUDA libraries.
            raise RuntimeError(
                f"ONNX Runtime could not create the providers {failed} and fell back to {created}; "
                + "see its log for the missing libraries."
            )
        self._input_types: dict[str, type[np.generic]] = self._element_types(self._session.get_inputs(), "input")
        self._output_types: dict[str, type[np.generic]] = self._element_types(self._session.get_outputs(), "output")
        self._input_shapes: dict[str, tuple[int | str | None, ...]] = {
            node_arg.name: tuple(node_arg.shape) for node_arg in self._session.get_inputs()
        }
        first_provider: OnnxExecutionProvider = OnnxExecutionProvider(created[0])
        self._is_cuda_session: bool = first_provider.is_cuda
        self._device_id: int = self._device_id_of(self._session, first_provider)
        self._tensor_device: torch.device = (
            torch.device(Device.CUDA, self._device_id) if self._is_cuda_session else torch.device(Device.CPU)
        )
        self._is_dlpack_supported: bool = hasattr(onnxruntime.OrtValue, "__dlpack__")

    @staticmethod
    def available_providers() -> frozenset[OnnxExecutionProvider]:
        """
        List the providers the installed ONNX Runtime offers.

        Returns
        -------
        frozenset[OnnxExecutionProvider]
            Offered providers known to ``OnnxExecutionProvider``.

        Raises
        ------
        ModuleNotFoundError
            If ONNX Runtime is not installed.
        """
        if find_spec("onnxruntime") is None:
            raise ModuleNotFoundError(
                "ONNX models need ONNX Runtime. Install it with: uv pip install 'inference-engine[onnx]' "
                + "--extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/ "
                + "(onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT)",
                name="onnxruntime",
            )
        import onnxruntime

        offered: list[str] = cast(list[str], onnxruntime.get_available_providers())
        known: set[str] = {str(provider) for provider in OnnxExecutionProvider}
        return frozenset(OnnxExecutionProvider(name) for name in offered if name in known)

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Inputs declared by the model.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """
        return tuple(self._input_types)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs declared by the model.

        Returns
        -------
        tuple[str, ...]
            Output names.
        """
        return tuple(self._output_types)

    @property
    def input_types(self) -> dict[str, type[np.generic]]:
        """
        Element type each input declares, which ``run`` converts the input to.

        Returns
        -------
        dict[str, type[np.generic]]
            NumPy type of every input, in model order.
        """
        return dict(self._input_types)

    @property
    def output_types(self) -> dict[str, type[np.generic]]:
        """
        Element type each output declares.

        Returns
        -------
        dict[str, type[np.generic]]
            NumPy type of every output, in model order.
        """
        return dict(self._output_types)

    @property
    def providers(self) -> tuple[OnnxExecutionProvider, ...]:
        """
        Providers the session runs on, in priority order.

        Returns
        -------
        tuple[OnnxExecutionProvider, ...]
            Session providers.
        """
        return tuple(OnnxExecutionProvider(name) for name in self._session.get_providers())

    @property
    def provider_options(self) -> dict[OnnxExecutionProvider, dict[str, str]]:
        """
        Options every session provider runs with, as ONNX Runtime reports them, defaults included.

        Returns
        -------
        dict[OnnxExecutionProvider, dict[str, str]]
            Options keyed by ONNX Runtime option name, for every provider of ``providers``.
        """
        reported: dict[str, dict[str, str]] = self._session.get_provider_options()
        return {provider: dict(reported.get(str(provider), {})) for provider in self.providers}

    @property
    def tensor_device(self) -> torch.device:
        """
        Memory of the first session provider, where ``run_tensors`` binds inputs and returns outputs.

        Returns
        -------
        torch.device
            ``cuda:<device_id>`` for TensorRT and CUDA, the CPU otherwise.
        """
        return self._tensor_device

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run the model on tensors bound in place, without passing through NumPy.

        Each input is detached, moved once to ``tensor_device`` when it is elsewhere, converted to the element type its
        model input declares and made contiguous; inputs already in that form are bound as they are. Outputs are
        allocated by ONNX Runtime on ``tensor_device`` for every call, so tensors kept from earlier calls are never
        overwritten.

        On CUDA, the current PyTorch stream of ``tensor_device`` is synchronized before the run, because ONNX Runtime
        computes on its own stream: this completes the inputs, and lets ONNX Runtime reuse the memory of outputs of
        earlier calls, once freed, only after the PyTorch work queued on them. ONNX Runtime synchronizes its stream
        before returning, so the outputs are complete and may be read on any stream. Work queued on other PyTorch
        streams must be synchronized by the caller.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Exactly the inputs of ``input_names``, on any device.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output of ``output_names``, in that order, on ``tensor_device`` in the element type it declares.

        Raises
        ------
        ValueError
            If an input is missing or not taken by the model, or ``coreml.fixed_batch_size`` applies and an
            input or output does not have one row per row of the others.
        RuntimeError
            If the installed ONNX Runtime cannot export outputs through DLPack, or the session computes on CUDA but the
            installed PyTorch has no CUDA.
        TypeError
            If floating-point values are given for an input the model declares as integers.
        """
        checked: dict[str, torch.Tensor] = self._checked(inputs)
        if not self._is_dlpack_supported:
            raise RuntimeError(
                "run_tensors needs an ONNX Runtime whose OrtValue supports DLPack (1.32 is known to). "
                + "Upgrade onnxruntime or onnxruntime-gpu, or use run."
            )
        if self._is_cuda_session and not torch.cuda.is_available():
            raise RuntimeError("the session computes on CUDA, but PyTorch has no CUDA to bind its tensors on.")
        if self._fixed_batch is not None:
            return self._fixed_batch.run(checked, self._run_bound)
        return self._run_bound(checked)

    def _run_bound(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device: torch.device = self._tensor_device
        for name, tensor in inputs.items():
            if tensor.is_floating_point() and issubclass(self._input_types[name], np.integer):
                raise TypeError(
                    f"the model input {name!r} takes {self._input_types[name].__name__}. got {tensor.dtype}"
                )
            self._check_shape(name, tuple(tensor.shape))
        # The bound tensors must stay referenced until the run ends, since ONNX Runtime reads their memory.
        tensors: dict[str, torch.Tensor] = {
            name: HostUploader.move(tensor.detach(), device, self.TENSOR_TYPES[self._input_types[name]]).contiguous()
            for name, tensor in inputs.items()
        }
        if self._is_cuda_session:
            torch.cuda.current_stream(device).synchronize()
        binding: OnnxIOBinding = self._session.io_binding()
        for name, tensor in tensors.items():
            binding.bind_input(
                name, device.type, self._device_id, self._input_types[name], tuple(tensor.shape), tensor.data_ptr()
            )
        for name in self._output_types:
            binding.bind_output(name, device.type, self._device_id)
        self._session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        values: Sequence[OnnxValue] = binding.get_outputs()
        return {name: from_dlpack(value) for name, value in zip(self._output_types, values, strict=True)}

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        if self._fixed_batch is not None:
            tensors: dict[str, torch.Tensor] = {
                name: torch.from_numpy(np.require(values, requirements=["C", "W"])) for name, values in inputs.items()
            }
            outputs: dict[str, torch.Tensor] = self._fixed_batch.run(tensors, self._run_bound)
            return {name: self.to_array(value) for name, value in outputs.items()}
        feed: dict[str, Array] = {
            name: self._converted(name, values, self._input_types[name]) for name, values in inputs.items()
        }
        for name, values in feed.items():
            self._check_shape(name, values.shape)
        output_names: list[str] = list(self._output_types)
        returned: list[object] = list(self._session.run(output_names, feed))
        return {name: np.asarray(value) for name, value in zip(output_names, returned, strict=True)}

    def _check_shape(self, name: str, shape: tuple[int, ...]) -> None:
        declared: tuple[int | str | None, ...] = self._input_shapes[name]
        # An empty shape stands for scalars and for shapes the model does not tell.
        if not declared:
            return
        is_same_rank: bool = len(shape) == len(declared)
        if is_same_rank and all(
            size == given for size, given in zip(declared, shape, strict=True) if isinstance(size, int)
        ):
            return
        message: str = f"the model input {name!r} takes the shape {list(declared)}. got {list(shape)}"
        if is_same_rank and isinstance(declared[0], int) and shape[0] != declared[0]:
            message += (
                f"; the model was exported for exactly {declared[0]} rows: if they are a batch, set the batch_size of "
                + "the RuntimeSettings accordingly or export with a dynamic batch axis."
            )
        raise ValueError(message)

    @staticmethod
    def _open_session(
        model_path: Path, options: OnnxSessionOptions, providers: list[tuple[str, dict[str, str]]]
    ) -> OnnxSession:
        import onnxruntime

        # The errors of ONNX Runtime inherit Exception only.
        errors: ModuleType = import_module("onnxruntime.capi.onnxruntime_pybind11_state")
        try:
            return cast(
                OnnxSession,
                # ONNX Runtime would otherwise answer a failure of a provider, even in the middle of a run, by moving
                # the session to the CPU with no more than a printed line.
                onnxruntime.InferenceSession(
                    str(model_path), sess_options=options, providers=providers, enable_fallback=0
                ),
            )
        except (errors.InvalidArgument, errors.InvalidGraph, errors.InvalidProtobuf) as error:
            raise ValueError(f"{model_path} is not an ONNX model ONNX Runtime can load: {error}") from error
        except (
            errors.EngineError,
            errors.EPFail,
            errors.Fail,
            errors.NotImplemented,
            errors.RuntimeException,
        ) as error:
            raise RuntimeError(f"ONNX Runtime could not load {model_path}: {error}") from error

    @staticmethod
    def _row_dimensions(model_path: Path, size: int) -> set[str]:
        import onnxruntime

        # Opened only to read the input shapes, so without optimizing the model.
        options: OnnxSessionOptions = cast(OnnxSessionOptions, onnxruntime.SessionOptions())
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        session: OnnxSession = OnnxModelRuntime._open_session(
            model_path, options, [(str(OnnxExecutionProvider.CPU), {})]
        )
        names: set[str] = set()
        for node_arg in session.get_inputs():
            rows: int | str | None = node_arg.shape[0] if node_arg.shape else None
            if isinstance(rows, int) and rows != size:
                raise ValueError(
                    f"the model input {node_arg.name!r} takes {rows} rows, not the fixed_batch_size {size}."
                )
            if isinstance(rows, str):
                names.add(rows)
        return names

    @staticmethod
    def _cuda_device_id() -> int:
        return torch.cuda.current_device() if torch.cuda.is_available() else 0

    @staticmethod
    def _device_id_of(session: OnnxSession, provider: OnnxExecutionProvider) -> int:
        if not provider.is_cuda:
            return 0
        options: dict[str, str] = session.get_provider_options().get(str(provider), {})
        return int(options.get("device_id", "0"))

    @classmethod
    def _element_types(cls, node_args: Sequence[OnnxNodeArg], kind: str) -> dict[str, type[np.generic]]:
        element_types: dict[str, type[np.generic]] = {}
        for node_arg in node_args:
            element_type: type[np.generic] | None = cls.ELEMENT_TYPES.get(node_arg.type)
            if element_type is None:
                raise TypeError(f"the model {kind} {node_arg.name!r} has the unsupported type {node_arg.type}.")
            element_types[node_arg.name] = element_type
        return element_types
