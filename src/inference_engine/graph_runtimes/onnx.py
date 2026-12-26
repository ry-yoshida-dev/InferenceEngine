from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import torch
from torch.utils.dlpack import from_dlpack

from ..array_types import Array
from ..graph_runtime import GraphRuntime
from ..onnx_protocols import OnnxIOBinding, OnnxNodeArg, OnnxSession, OnnxValue
from ..options import Device, OnnxExecutionProvider


class OnnxGraphRuntime(GraphRuntime):
    """
    Runs an ONNX graph in-process with ONNX Runtime.

    Inputs are converted to the element type each graph input declares, so callers pass what their pre-processing
    produces. ONNX Runtime is an optional dependency, imported only when a graph is opened.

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

    def __init__(self, model_path: Path, providers: Sequence[OnnxExecutionProvider]) -> None:
        """
        Open an inference session on a graph.

        Parameters
        ----------
        model_path : Path
            ``.onnx`` file; external weights saved next to it are found by ONNX Runtime.
        providers : Sequence[OnnxExecutionProvider]
            Execution providers in priority order.

        Raises
        ------
        FileNotFoundError
            If ``model_path`` does not exist.
        ValueError
            If ``providers`` is empty.
        RuntimeError
            If a provider is not offered by the installed ONNX Runtime.
        ModuleNotFoundError
            If ONNX Runtime is not installed.
        TypeError
            If a graph input or output has an element type without a NumPy counterpart.
        """
        if not model_path.is_file():
            raise FileNotFoundError(f"no ONNX graph at {model_path}")
        if not providers:
            raise ValueError("providers must not be empty.")
        unavailable: list[str] = [str(provider) for provider in providers if provider not in self.available_providers()]
        if unavailable:
            raise RuntimeError(f"ONNX Runtime does not offer the providers {unavailable}.")
        import onnxruntime

        self._session: OnnxSession = cast(
            OnnxSession,
            onnxruntime.InferenceSession(str(model_path), providers=[str(provider) for provider in providers]),
        )
        self._input_types: dict[str, type[np.generic]] = self._element_types(self._session.get_inputs(), "input")
        self._output_types: dict[str, type[np.generic]] = self._element_types(self._session.get_outputs(), "output")
        first_provider: OnnxExecutionProvider = OnnxExecutionProvider(self._session.get_providers()[0])
        self._is_cuda_session: bool = first_provider.is_cuda
        self._device_id: int = self._device_id_of(self._session, first_provider)
        self._tensor_device: torch.device = (
            torch.device("cuda", self._device_id) if self._is_cuda_session else torch.device("cpu")
        )
        self._is_dlpack_supported: bool = hasattr(onnxruntime.OrtValue, "__dlpack__")

    @classmethod
    def on_device(cls, model_path: Path, device: Device) -> "OnnxGraphRuntime":
        """
        Open a graph on the providers of a device, as ``OnnxExecutionProvider.for_device`` picks them.

        Parameters
        ----------
        model_path : Path
            ``.onnx`` file.
        device : Device
            Device to run on.

        Returns
        -------
        OnnxGraphRuntime
            Runtime of the graph.
        """
        return cls(model_path, OnnxExecutionProvider.for_device(device, cls.available_providers()))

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
                "ONNX graphs need ONNX Runtime. Install it with: pip install 'inference-engine[onnx]' "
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
        Inputs declared by the graph.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """
        return tuple(self._input_types)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs declared by the graph.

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
            NumPy type of every input, in graph order.
        """
        return dict(self._input_types)

    @property
    def output_types(self) -> dict[str, type[np.generic]]:
        """
        Element type each output declares.

        Returns
        -------
        dict[str, type[np.generic]]
            NumPy type of every output, in graph order.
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
        Run the graph on tensors bound in place, without passing through NumPy.

        Each input is detached, moved once to ``tensor_device`` when it is elsewhere, converted to the element type its
        graph input declares and made contiguous; inputs already in that form are bound as they are. Outputs are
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
            If an input is missing or not taken by the graph.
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
            name: tensor.detach().to(device=device, dtype=self.TENSOR_TYPES[self._input_types[name]]).contiguous()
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
                raise TypeError(f"the graph {kind} {node_arg.name!r} has the unsupported type {node_arg.type}.")
            element_types[node_arg.name] = element_type
        return element_types
