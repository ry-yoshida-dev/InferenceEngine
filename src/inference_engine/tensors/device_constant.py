from collections.abc import Sequence

import numpy as np
import torch

from ..array_types import Array
from ..options import Device
from .host_uploader import HostUploader


class DeviceConstant:
    """
    A constant copied to each device and element type once and reused, such as a normalization mean or an index
    permutation.

    Building the constant with ``torch.tensor(..., device=cuda)`` on every call makes the host wait for the device each
    time; the owner of a ``DeviceConstant`` uploads it on first use and then only looks it up.
    """

    def __init__(self, values: Array | Sequence[float], shape: tuple[int, ...] | None = None) -> None:
        """
        Parameters
        ----------
        values : Array | Sequence[float]
            The constant, copied.
        shape : tuple[int, ...] | None
            Shape of the tensor, such as ``(1, 3, 1, 1)`` for a value per channel; None keeps the shape of ``values``.

        Raises
        ------
        ValueError
            If ``shape`` does not hold the values.
        """
        constant: Array = np.array(values)
        self._values: Array = constant if shape is None else constant.reshape(shape)
        self._tensors: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def on(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        Get the constant on a device.

        Parameters
        ----------
        device : torch.device
            Device of the result; ``cuda`` without an index is the current CUDA device.
        dtype : torch.dtype
            Element type of the result.

        Returns
        -------
        torch.Tensor
            The constant, uploaded on the first request for this device and type. It is shared by every caller and
            must not be modified.
        """
        if device == torch.device(Device.CUDA):
            device = torch.device(Device.CUDA, torch.cuda.current_device())
        key: tuple[torch.device, torch.dtype] = (device, dtype)
        tensor: torch.Tensor | None = self._tensors.get(key)
        if tensor is None:
            # A tensor made in inference mode could not take part in a later backward pass.
            with torch.inference_mode(False):
                tensor = HostUploader.tensor(self._values, dtype, device)
            self._tensors[key] = tensor
        return tensor
