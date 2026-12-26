from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .value import OnnxValue


class OnnxIOBinding(Protocol):
    """
    ONNX Runtime IOBinding, which runs a session on memory the caller places, as far as ``OnnxGraphRuntime`` uses it.

    ONNX Runtime ships no type information, so its binding is viewed through this protocol.
    """

    def bind_input(
        self,
        name: str,
        device_type: str,
        device_id: int,
        element_type: type[np.generic],
        shape: Sequence[int],
        buffer_ptr: int,
    ) -> None:
        """
        Bind a graph input to memory the caller owns and keeps alive until the run ends.

        Parameters
        ----------
        name : str
            Input name.
        device_type : str
            Device of the memory, e.g. ``cpu`` or ``cuda``.
        device_id : int
            Index of the device.
        element_type : type[np.generic]
            Element type of the memory.
        shape : Sequence[int]
            Shape of the contiguous memory.
        buffer_ptr : int
            Address of the first element.
        """
        ...

    def bind_output(self, name: str, device_type: str, device_id: int) -> None:
        """
        Bind a graph output to memory ONNX Runtime allocates on a device for each run, whatever its shape.

        Parameters
        ----------
        name : str
            Output name.
        device_type : str
            Device to allocate on, e.g. ``cpu`` or ``cuda``.
        device_id : int
            Index of the device.
        """
        ...

    def synchronize_outputs(self) -> None:
        """
        Wait until the outputs of the last run are written.
        """
        ...

    def get_outputs(self) -> Sequence[OnnxValue]:
        """
        List the outputs of the last run, where they were bound.

        Returns
        -------
        Sequence[OnnxValue]
            Outputs in binding order.
        """
        ...
