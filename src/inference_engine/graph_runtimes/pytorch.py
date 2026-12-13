from collections.abc import Sequence
from typing import cast

import numpy as np
import torch

from ..array_types import Array
from ..graph_runtime import GraphRuntime
from ..runtimes import TorchRuntime


class TorchGraphRuntime(GraphRuntime):
    """
    Runs a PyTorch module as a graph of named arrays, on the device and precision of a ``TorchRuntime``.

    The module takes its inputs as keyword arguments named as ``input_names`` and returns one tensor, or a tuple of
    tensors in ``output_names`` order. Floating-point inputs are cast to the runtime precision; other inputs keep their
    type. Outputs come back on the CPU, bfloat16 widened to float32, which NumPy lacks.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        runtime: TorchRuntime,
        input_names: Sequence[str],
        output_names: Sequence[str],
    ) -> None:
        """
        Prepare the module on the runtime device and precision.

        Parameters
        ----------
        module : torch.nn.Module
            Module to run, prepared in place.
        runtime : TorchRuntime
            Device and precision to run on.
        input_names : Sequence[str]
            Keyword arguments of the module's ``forward``.
        output_names : Sequence[str]
            Names given to the returned tensors, in order.

        Raises
        ------
        ValueError
            If ``input_names`` or ``output_names`` is empty or repeats a name.
        """
        for kind, names in (("input_names", input_names), ("output_names", output_names)):
            if not names or len(set(names)) != len(names):
                raise ValueError(f"{kind} must be non-empty and unique. got {list(names)}")
        self._module: torch.nn.Module = module
        self._runtime: TorchRuntime = runtime
        self._input_names: tuple[str, ...] = tuple(input_names)
        self._output_names: tuple[str, ...] = tuple(output_names)
        runtime.prepare_model(module)

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Keyword arguments of the module's ``forward``.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """
        return self._input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names given to the returned tensors.

        Returns
        -------
        tuple[str, ...]
            Output names.
        """
        return self._output_names

    @property
    def runtime(self) -> TorchRuntime:
        """
        Device and precision the module runs on.

        Returns
        -------
        TorchRuntime
            Runtime of the module.
        """
        return self._runtime

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        tensors: dict[str, torch.Tensor] = {name: self._to_tensor(values) for name, values in inputs.items()}
        with torch.inference_mode():
            outputs: object = self._module(**tensors)
        values: tuple[object, ...] = cast(tuple[object, ...], outputs) if isinstance(outputs, tuple) else (outputs,)
        if len(values) != len(self._output_names):
            raise RuntimeError(f"the module returned {len(values)} outputs, not {len(self._output_names)}.")
        return {name: self._to_array(value) for name, value in zip(self._output_names, values, strict=True)}

    def _to_tensor(self, values: Array) -> torch.Tensor:
        tensor: torch.Tensor = torch.from_numpy(np.ascontiguousarray(values))
        return self._runtime.to_model_input(tensor) if tensor.is_floating_point() else self._runtime.to_device(tensor)

    @staticmethod
    def _to_array(value: object) -> Array:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"the module must return tensors. got {type(value)}")
        tensor: torch.Tensor = value.detach()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        return tensor.cpu().numpy()
