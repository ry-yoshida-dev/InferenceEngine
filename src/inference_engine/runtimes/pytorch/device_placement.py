import torch

from ...options import Device, Precision
from ...tensors import HostUploader


class TorchDevicePlacement:
    """
    Places PyTorch models and their inputs on a requested device and precision.

    Models backed by PyTorch hold one; models backed by ONNX Runtime, TensorRT or Triton place their inputs
    themselves.
    """

    def __init__(self, device: Device, precision: Precision) -> None:
        """
        Parameters
        ----------
        device : Device
            Device to run on; ``AUTO`` picks CUDA, then MPS, then the CPU. CUDA is the current CUDA device of the
            calling thread, kept for the calls of every other thread.
        precision : Precision
            Precision of the model weights and floating-point inputs.

        Raises
        ------
        RuntimeError
            If an explicitly requested GPU backend, or bfloat16 on CUDA, is unavailable.
        ValueError
            If the precision is not supported on the CPU and the device resolves to the CPU.
        """
        self._device: torch.device = self._resolve_device(device)
        if self._device.type == Device.CPU and not precision.is_cpu_supported:
            raise ValueError(f"{precision} precision is not supported on the CPU.")
        if precision is Precision.BFLOAT16 and self._device.type == Device.CUDA and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 was requested but the CUDA device does not support it.")
        self._precision: Precision = precision
        self._dtype: torch.dtype = self._resolve_dtype(precision)

    @property
    def device(self) -> torch.device:
        """
        Device the model runs on.

        Returns
        -------
        torch.device
            Resolved device, with its index on CUDA.
        """
        return self._device

    @property
    def precision(self) -> Precision:
        """
        Precision of the model weights and floating-point inputs.

        Returns
        -------
        Precision
            Requested precision.
        """
        return self._precision

    @property
    def dtype(self) -> torch.dtype:
        """
        Floating-point type of the model weights and floating-point inputs.

        Returns
        -------
        torch.dtype
            dtype of ``precision``.
        """
        return self._dtype

    def prepare_model(self, model: torch.nn.Module) -> None:
        """
        Put a model in evaluation mode on the resolved device, its floating-point weights and buffers in the resolved
        dtype. Integer, boolean and complex ones, such as rotary position embeddings, keep their type.

        Parameters
        ----------
        model : torch.nn.Module
            Model to prepare in place.
        """
        model.eval()
        # ``model.to(dtype)`` would also cast complex tensors, dropping their imaginary part.
        match self._precision:
            case Precision.FLOAT32:
                model.float()
            case Precision.FLOAT16:
                model.half()
            case Precision.BFLOAT16:
                model.bfloat16()
        model.to(self._device)

    def to_model_input(self, values: torch.Tensor) -> torch.Tensor:
        """
        Move floating-point model inputs (pixels, coordinates, mask logits) to the resolved device and dtype, without
        waiting for the device.

        Parameters
        ----------
        values : torch.Tensor
            Preprocessed floating-point input.

        Returns
        -------
        torch.Tensor
            Input ready for the model.
        """
        return HostUploader.move(values, self._device, self._dtype)

    def to_device(self, values: torch.Tensor) -> torch.Tensor:
        """
        Move non-floating-point model inputs (token ids, labels, attention masks) to the resolved device, without
        waiting for it.

        Parameters
        ----------
        values : torch.Tensor
            Preprocessed input whose dtype must be kept.

        Returns
        -------
        torch.Tensor
            Input on the resolved device.
        """
        return HostUploader.move(values, self._device)

    @staticmethod
    def _resolve_dtype(precision: Precision) -> torch.dtype:
        match precision:
            case Precision.FLOAT32:
                return torch.float32
            case Precision.FLOAT16:
                return torch.float16
            case Precision.BFLOAT16:
                return torch.bfloat16

    @staticmethod
    def _resolve_device(device: Device) -> torch.device:
        # Every thread has a current CUDA device of its own, so a device without an index would change with the thread.
        match device:
            case Device.AUTO:
                if torch.cuda.is_available():
                    return torch.device(Device.CUDA, torch.cuda.current_device())
                if torch.backends.mps.is_available():
                    return torch.device(Device.MPS)
                return torch.device(Device.CPU)
            case Device.CPU:
                return torch.device(Device.CPU)
            case Device.CUDA:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA was requested but is not available.")
                return torch.device(Device.CUDA, torch.cuda.current_device())
            case Device.MPS:
                if not torch.backends.mps.is_available():
                    raise RuntimeError("MPS was requested but is not available.")
                return torch.device(Device.MPS)
