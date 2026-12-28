from abc import ABC, abstractmethod
from collections.abc import Mapping

import numpy as np
import torch

from ..array_types import Array
from ..options import Device


class ModelRuntime(ABC):
    """
    Executes one model that takes and returns named arrays, whatever framework runs it.

    Callers prepare the inputs and read the outputs by name only, so the same pre-processing and post-processing serve
    a PyTorch module, an in-process ONNX model or a model on a Triton server. Subclasses run the model; the inputs are
    checked here. ``run_tensors`` takes and returns tensors instead, so features passed from one model to the next
    stay on ``tensor_device``, such as the GPU a PyTorch module or an ONNX Runtime CUDA session runs on.
    """

    @property
    @abstractmethod
    def input_names(self) -> tuple[str, ...]:
        """
        Names of the inputs the model takes, every one required.

        Returns
        -------
        tuple[str, ...]
            Input names in model order.
        """

    @property
    @abstractmethod
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs the model returns.

        Returns
        -------
        tuple[str, ...]
            Output names in model order.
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
        Run the model.

        Parameters
        ----------
        inputs : Mapping[str, Array]
            Exactly the inputs of ``input_names``; each runtime converts them to the element type the model expects.

        Returns
        -------
        dict[str, Array]
            Every output of ``output_names``, in that order, on the CPU. The arrays are writable and belong to the
            caller: they share no memory with the inputs or the model.

        Raises
        ------
        ValueError
            If an input is missing or not taken by the model, or has a shape an ONNX model does not take.
        TypeError
            If an exported model is given complex values, or floating-point values for an input it declares as integers.
        """
        return self._run(self._checked(inputs))

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run the model on tensors.

        Each runtime keeps the tensors on ``tensor_device`` where it can:

        - ``TorchModelRuntime`` passes them to its module and returns them as the module did, without copies.
        - ``OnnxModelRuntime`` binds them to ONNX Runtime in place and returns the outputs ONNX Runtime allocated, on
          CUDA for a CUDA or TensorRT session and on the CPU otherwise, without passing through NumPy.
        - Any other runtime, such as ``TritonModelRuntime``, runs ``run`` on the inputs copied to the CPU, bfloat16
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
            If an input is missing or not taken by the model, or has a shape an ONNX model does not take.
        TypeError
            If an exported model is given complex values, or floating-point values for an input it declares as integers.
        """
        # The inputs are only read, so those on the CPU are not copied.
        arrays: dict[str, Array] = {
            name: self._host_array(tensor, is_copied=False) for name, tensor in self._checked(inputs).items()
        }
        return {name: torch.from_numpy(values) for name, values in self._run(arrays).items()}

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
            Values on the CPU, sharing no memory with the tensor.
        """
        return ModelRuntime._host_array(tensor, is_copied=True)

    def select_inputs[ValueT](self, features: Mapping[str, ValueT]) -> dict[str, ValueT]:
        """
        Pick the inputs of the model out of a larger mapping, such as the full output of a tokenizer.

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
            If an input of the model is missing from ``features``.
        """
        missing: list[str] = [name for name in self.input_names if name not in features]
        if missing:
            raise ValueError(f"the model inputs {missing} are missing. got {sorted(features)}")
        return {name: features[name] for name in self.input_names}

    @staticmethod
    def _host_array(tensor: torch.Tensor, *, is_copied: bool) -> Array:
        dtype: torch.dtype = torch.float32 if tensor.dtype == torch.bfloat16 else tensor.dtype
        return tensor.detach().to(device=Device.CPU, dtype=dtype, copy=is_copied).numpy()

    @staticmethod
    def _check_type(name: str, values: Array | torch.Tensor, element_type: type[np.generic]) -> None:
        is_complex: bool
        is_floating: bool
        if isinstance(values, torch.Tensor):
            is_complex, is_floating = values.is_complex(), values.is_floating_point()
        else:
            is_complex, is_floating = values.dtype.kind == "c", values.dtype.kind == "f"
        # Converting would drop imaginary parts, cut off fractions and turn NaN into a number without a word.
        if is_complex or (is_floating and issubclass(element_type, np.integer)):
            raise TypeError(f"the model input {name!r} takes {element_type.__name__}. got {values.dtype}")

    @staticmethod
    def _converted(name: str, values: Array, element_type: type[np.generic]) -> Array:
        ModelRuntime._check_type(name, values, element_type)
        return np.asarray(values, dtype=element_type, order="C")

    def _checked[ValueT](self, inputs: Mapping[str, ValueT]) -> dict[str, ValueT]:
        missing: list[str] = [name for name in self.input_names if name not in inputs]
        unexpected: list[str] = sorted(set(inputs) - set(self.input_names))
        if missing or unexpected:
            raise ValueError(
                f"the model takes the inputs {list(self.input_names)}. missing {missing}, unexpected {unexpected}"
            )
        return {name: inputs[name] for name in self.input_names}

    @abstractmethod
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        """
        Run the model on checked inputs.

        Parameters
        ----------
        inputs : dict[str, Array]
            Exactly the inputs of ``input_names``, in that order.

        Returns
        -------
        dict[str, Array]
            Every output of ``output_names``, in that order, on the CPU, as writable arrays of their own.
        """
