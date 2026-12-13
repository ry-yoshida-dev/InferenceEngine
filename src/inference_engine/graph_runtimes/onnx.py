from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import ClassVar, cast

import numpy as np

from ..array_types import Array
from ..graph_runtime import GraphRuntime
from ..onnx_protocols import OnnxSession
from ..options import Device, OnnxExecutionProvider


class OnnxGraphRuntime(GraphRuntime):
    """
    Runs an ONNX graph in-process with ONNX Runtime.

    Inputs are converted to the element type each graph input declares, so callers pass what their pre-processing
    produces. ONNX Runtime is an optional dependency, imported only when a graph is opened.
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
            If a graph input has an element type without a NumPy counterpart.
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
        self._input_types: dict[str, type[np.generic]] = {}
        for graph_input in self._session.get_inputs():
            element_type: type[np.generic] | None = self.ELEMENT_TYPES.get(graph_input.type)
            if element_type is None:
                raise TypeError(f"the graph input {graph_input.name!r} has the unsupported type {graph_input.type}.")
            self._input_types[graph_input.name] = element_type
        self._output_names: tuple[str, ...] = tuple(output.name for output in self._session.get_outputs())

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
        return self._output_names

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

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        feed: dict[str, Array] = {
            name: np.ascontiguousarray(values, dtype=self._input_types[name]) for name, values in inputs.items()
        }
        outputs: list[object] = list(self._session.run(list(self._output_names), feed))
        return {name: np.asarray(value) for name, value in zip(self._output_names, outputs, strict=True)}
