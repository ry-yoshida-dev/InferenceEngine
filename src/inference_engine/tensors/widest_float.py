import torch

from ..options import Device


class WidestFloat:
    """
    Widest floating-point type a device computes in, for values that must keep their precision.

    Geometry such as pixel coordinates is computed in ``float64``, as NumPy does, except on Apple MPS devices, which
    have no ``float64``. The weights and inputs of a model take ``TorchDevicePlacement.dtype`` instead.
    """

    @staticmethod
    def of(device: torch.device) -> torch.dtype:
        """
        Choose the type for a device.

        Parameters
        ----------
        device : torch.device
            Device the values are computed on.

        Returns
        -------
        torch.dtype
            ``float32`` on MPS, ``float64`` elsewhere.
        """
        return torch.float32 if device.type == Device.MPS else torch.float64
