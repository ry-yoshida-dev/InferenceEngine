from collections.abc import Sequence

import numpy as np
import torch

from ..array_types import Array
from ..options import Device


class HostUploader:
    """
    Copies host values to a device without making the host wait for the device.

    ``torch.tensor(values, device=cuda)`` and ``.to(cuda)`` return only after the work queued on the device and the
    copy have finished. Here the values are staged in memory that nothing else writes to, pinned for CUDA, and copied
    with ``non_blocking=True``; PyTorch keeps the staging memory until the copy has run, so the caller may overwrite
    or free its own at once. The one exception is a tensor the caller pinned: it is copied to CUDA from where it is
    and must not be overwritten before the copy has run.
    """

    @staticmethod
    def tensor(
        values: Array | Sequence[float] | Sequence[Sequence[float]], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """
        Copy host values to a device.

        Parameters
        ----------
        values : Array | Sequence[float] | Sequence[Sequence[float]]
            NumPy array, writable or not, or numbers.
        dtype : torch.dtype
            Element type of the result.
        device : torch.device
            Destination.

        Returns
        -------
        torch.Tensor
            The values on ``device``, sharing no memory with ``values``.
        """
        if isinstance(values, np.ndarray) and device.type != Device.CPU:
            return HostUploader.move(HostUploader.view(values), device, dtype)
        host: Array = np.asarray(values, order="C")
        return HostUploader.move(torch.tensor(host, dtype=dtype), device)

    @staticmethod
    def view(values: Array) -> torch.Tensor:
        """
        Take a NumPy array as a CPU tensor, copying it only when PyTorch cannot share its memory.

        Parameters
        ----------
        values : Array
            Array of a type PyTorch has.

        Returns
        -------
        torch.Tensor
            Tensor sharing the memory of a writable array. A read-only array is copied, since PyTorch has no
            read-only tensors, and so is one that is not contiguous.
        """
        host: Array = np.asarray(values, order="C")
        return torch.from_numpy(host) if host.flags.writeable else torch.tensor(host)

    @staticmethod
    def move(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
        """
        Move a tensor to a device, converting it on the side where that transfers fewer bytes.

        Converting to a type that is not wider happens before the transfer, so ``float64`` never reaches a device
        without it, such as MPS. A copy to the CPU waits for the device, since its values could be read too early
        otherwise.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor on any device.
        device : torch.device
            Destination.
        dtype : torch.dtype | None
            Element type of the result; None keeps the tensor's.

        Returns
        -------
        torch.Tensor
            The tensor on ``device``; itself when it is already there with the requested type.
        """
        target: torch.dtype = tensor.dtype if dtype is None else dtype
        source: torch.Tensor = tensor.to(target) if target.itemsize <= tensor.dtype.itemsize else tensor
        return HostUploader._transfer(source, device).to(target)

    @staticmethod
    def _transfer(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        # Staging is skipped for tensors that require gradients, which plain copies propagate.
        if tensor.device.type != Device.CPU or tensor.requires_grad:
            return tensor.to(device)
        match device.type:
            case Device.CUDA:
                return tensor.pin_memory().to(device, non_blocking=True)
            case Device.MPS:
                # MPS reads the source while the copy runs, so it needs a source that nobody else holds.
                return tensor.clone().to(device, non_blocking=True)
            case _:
                return tensor.to(device)
