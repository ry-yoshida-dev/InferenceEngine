from abc import ABC, abstractmethod
from collections.abc import Mapping

import numpy as np
import torch

from ..array_types import Array
from ..options import Device


class GraphRuntime(ABC):
    """
    Executes one model graph that takes and returns named arrays, whatever framework runs it.

    Callers prepare the inputs and read the outputs by name only, so the same pre-processing and post-processing serve
    a PyTorch module, an in-process ONNX graph or a model on a Triton server. Subclasses run the graph; the inputs are
    checked here. ``run_tensors`` takes and returns tensors instead, so features passed from one graph to the next
    stay on ``tensor_device``, such as the GPU a PyTorch module or an ONNX Runtime CUDA session runs on.
    """

    @property
    @abstractmethod
    def input_names(self) -> tuple[str, ...]:
        """
        Names of the inputs the graph takes, every one required.

        Returns
        -------
        tuple[str, ...]
            Input names in graph order.
        """

    @property
    @abstractmethod
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs the graph returns.

        Returns
        -------
        tuple[str, ...]
            Output names in graph order.
        """

    @property
    def tensor_device(self) -> torch.device:
        """
        Device ``run_tensors`` returns outputs on; the CPU unless a runtime computes on another device.

        Returns
        -------
        torch.device
            Device of the ``run_tensors`` outputs.
        """
        return torch.device(Device.CPU)

    def run(self, inputs: Mapping[str, Array]) -> dict[str, Array]:
        """
        Run the graph.

        Parameters
        ----------
        inputs : Mapping[str, Array]
            Exactly the inputs of ``input_names``; each runtime converts them to the element type the graph expects.

        Returns
        -------
        dict[str, Array]
            Every output of ``output_names``, in that order, on the CPU.

        Raises
        ------
        ValueError
            If an input is missing or not taken by the graph.
        """
        return self._run(self._checked(inputs))

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run the graph on tensors.

        Each runtime keeps the tensors on ``tensor_device`` where it can:

        - ``TorchGraphRuntime`` passes them to its module and returns them as the module did, without copies.
        - ``OnnxGraphRuntime`` binds them to ONNX Runtime in place and returns the outputs ONNX Runtime allocated, on
          CUDA for a CUDA or TensorRT session and on the CPU otherwise, without passing through NumPy.
        - Any other runtime, such as ``TritonGraphRuntime``, runs ``run`` on the inputs copied to the CPU, bfloat16
          widened to float32, and returns the outputs as CPU tensors.

        Callers needing the outputs elsewhere move them themselves, e.g. with ``.cpu()``; a runtime would make the same
        copy.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Exactly the inputs of ``input_names``, on any device.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output of ``output_names``, in that order, on ``tensor_device``.

        Raises
        ------
        ValueError
            If an input is missing or not taken by the graph.
        """
        arrays: dict[str, Array] = {name: self.to_array(tensor) for name, tensor in inputs.items()}
        return {
            name: torch.from_numpy(np.require(values, requirements="W")) for name, values in self.run(arrays).items()
        }

    @staticmethod
    def to_array(tensor: torch.Tensor) -> Array:
        """
        Copy a tensor into a NumPy array, widening bfloat16, which NumPy lacks, to float32.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor on any device.

        Returns
        -------
        Array
            Values on the CPU.
        """
        detached: torch.Tensor = tensor.detach()
        if detached.dtype == torch.bfloat16:
            detached = detached.float()
        return detached.cpu().numpy()

    def select_inputs[ValueT](self, features: Mapping[str, ValueT]) -> dict[str, ValueT]:
        """
        Pick the inputs of the graph out of a larger mapping, such as the full output of a tokenizer.

        Parameters
        ----------
        features : Mapping[str, ValueT]
            Arrays or tensors containing every input of ``input_names``, and possibly others.

        Returns
        -------
        dict[str, ValueT]
            The inputs of ``input_names``.

        Raises
        ------
        ValueError
            If an input of the graph is missing from ``features``.
        """
        missing: list[str] = [name for name in self.input_names if name not in features]
        if missing:
            raise ValueError(f"the graph inputs {missing} are missing. got {sorted(features)}")
        return {name: features[name] for name in self.input_names}

    def _checked[ValueT](self, inputs: Mapping[str, ValueT]) -> dict[str, ValueT]:
        missing: list[str] = [name for name in self.input_names if name not in inputs]
        unexpected: list[str] = sorted(set(inputs) - set(self.input_names))
        if missing or unexpected:
            raise ValueError(
                f"the graph takes the inputs {list(self.input_names)}. missing {missing}, unexpected {unexpected}"
            )
        return {name: inputs[name] for name in self.input_names}

    @abstractmethod
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        """
        Run the graph on checked inputs.

        Parameters
        ----------
        inputs : dict[str, Array]
            Exactly the inputs of ``input_names``, in that order.

        Returns
        -------
        dict[str, Array]
            Every output of ``output_names``, in that order, on the CPU.
        """
