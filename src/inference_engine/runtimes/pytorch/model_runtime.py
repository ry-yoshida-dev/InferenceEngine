from collections.abc import Mapping, Sequence
from typing import cast

import torch

from ...array_types import Array
from ...tensors import HostUploader
from ..model_runtime import ModelRuntime
from .device_placement import TorchDevicePlacement


class TorchModelRuntime(ModelRuntime):
    """
    Runs a PyTorch module on named arrays, on the device and precision of a ``TorchDevicePlacement``.

    The module takes its inputs as keyword arguments named as ``input_names`` and returns one tensor, or a tuple of
    tensors in ``output_names`` order. Floating-point inputs are cast to the runtime precision; other inputs keep their
    type. ``run`` returns outputs on the CPU, bfloat16 widened to float32, which NumPy lacks; ``run_tensors`` returns
    them as the module did, on the runtime device.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        placement: TorchDevicePlacement,
        input_names: Sequence[str],
        output_names: Sequence[str],
    ) -> None:
        """
        Prepare the module on the runtime device and precision.

        Parameters
        ----------
        module : torch.nn.Module
            Module to run, prepared in place.
        placement : TorchDevicePlacement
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
        self._placement: TorchDevicePlacement = placement
        self._input_names: tuple[str, ...] = tuple(input_names)
        self._output_names: tuple[str, ...] = tuple(output_names)
        placement.prepare_model(module)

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
    def placement(self) -> TorchDevicePlacement:
        """
        Device and precision the module runs on.

        Returns
        -------
        TorchDevicePlacement
            Placement of the module.
        """
        return self._placement

    @property
    def tensor_device(self) -> torch.device:
        """
        Runtime device, which ``run_tensors`` returns outputs on.

        Returns
        -------
        torch.device
            Device of the module.
        """
        return self._placement.device

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run the module on tensors without copying them through NumPy.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Exactly the inputs of ``input_names``; floating-point inputs are cast to the runtime precision, and every
            input is moved to the runtime device when it is elsewhere.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output of ``output_names``, in that order, as the module returned it on the runtime device.

        Raises
        ------
        ValueError
            If an input is missing or not taken by the model.
        """
        return self._forward(self._checked(inputs))

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        outputs: dict[str, torch.Tensor] = self._forward(
            {name: HostUploader.view(values) for name, values in inputs.items()}
        )
        return {name: self.to_array(tensor) for name, tensor in outputs.items()}

    def _forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {
            name: self._placement.to_model_input(tensor)
            if tensor.is_floating_point()
            else self._placement.to_device(tensor)
            for name, tensor in inputs.items()
        }
        with torch.inference_mode():
            outputs: object = self._module(**tensors)
        values: tuple[object, ...] = cast(tuple[object, ...], outputs) if isinstance(outputs, tuple) else (outputs,)
        if len(values) != len(self._output_names):
            raise RuntimeError(f"the module returned {len(values)} outputs, not {len(self._output_names)}.")
        results: dict[str, torch.Tensor] = {}
        for name, value in zip(self._output_names, values, strict=True):
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"the module must return tensors. got {type(value)}")
            results[name] = value.detach()
        return results
