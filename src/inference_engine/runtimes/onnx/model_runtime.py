from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import torch
from torch.utils.dlpack import from_dlpack

from ...array_types import Array
from ...options import Device
from ...tensors import HostUploader
from ..model_runtime import ModelRuntime
from .library_types import OnnxIOBinding, OnnxNodeArg, OnnxSession, OnnxValue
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
        "tensor(int8)": np.int8,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }
    TENSOR_TYPES: ClassVar[dict[type[np.generic], torch.dtype]] = {
        np.float32: torch.float32,
        np.float16: torch.float16,
        np.float64: torch.float64,
        np.int64: torch.int64,
        np.int32: torch.int32,
        np.int8: torch.int8,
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
            If the accelerator cannot run on ``device``.
        RuntimeError
            If a derived provider is not offered by the installed ONNX Runtime, or ONNX Runtime could not create it.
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

        self._session: OnnxSession = cast(
            OnnxSession, onnxruntime.InferenceSession(str(model_path), providers=session_providers)
        )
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
            If an input is missing or not taken by the model.
        RuntimeError
            If the installed ONNX Runtime cannot export outputs through DLPack, or the session computes on CUDA but the
            installed PyTorch has no CUDA.
        """
        checked: dict[str, torch.Tensor] = self._checked(inputs)
        if not self._is_dlpack_supported:
            raise RuntimeError(
                "run_tensors needs an ONNX Runtime whose OrtValue supports DLPack (1.32 is known to). "
                + "Upgrade onnxruntime or onnxruntime-gpu, or use run."
            )
        if self._is_cuda_session and not torch.cuda.is_available():
            raise RuntimeError("the session computes on CUDA, but PyTorch has no CUDA to bind its tensors on.")
        device: torch.device = self._tensor_device
        # The bound tensors must stay referenced until the run ends, since ONNX Runtime reads their memory.
        tensors: dict[str, torch.Tensor] = {
            name: HostUploader.move(tensor.detach(), device, self.TENSOR_TYPES[self._input_types[name]]).contiguous()
            for name, tensor in checked.items()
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
        feed: dict[str, Array] = {
            name: np.ascontiguousarray(values, dtype=self._input_types[name]) for name, values in inputs.items()
        }
        output_names: list[str] = list(self._output_types)
        outputs: list[object] = list(self._session.run(output_names, feed))
        return {name: np.asarray(value) for name, value in zip(output_names, outputs, strict=True)}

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
