from collections.abc import Sequence

import torch


class HostDownloader:
    """
    Copies several device tensors to the host in one transfer, the counterpart of ``HostUploader``.

    Calling ``.cpu()`` on each tensor makes the host wait once per tensor; here it waits once. The tensors travel as
    the bytes of one buffer, so every value arrives bit for bit and no dtype has to hold all of them, which matters on
    devices without ``float64`` such as MPS.
    """

    @staticmethod
    def tensors(values: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """
        Copy tensors to the host, waiting for their device once.

        Parameters
        ----------
        values : Sequence[torch.Tensor]
            At least one tensor, all on the same device.

        Returns
        -------
        list[torch.Tensor]
            CPU tensors with the values, shapes and dtypes of ``values``, in their order.

        Raises
        ------
        ValueError
            If ``values`` is empty.
        """
        if not values:
            raise ValueError("at least one tensor is required.")
        # Wider elements first, so that every tensor starts at a multiple of its element size in the buffer.
        order: list[int] = sorted(range(len(values)), key=lambda index: -values[index].element_size())
        buffer: torch.Tensor = torch.cat(
            [values[index].reshape(-1).contiguous().view(torch.uint8) for index in order]
        ).cpu()
        parts: tuple[torch.Tensor, ...] = torch.split_with_sizes(
            buffer, [values[index].numel() * values[index].element_size() for index in order]
        )
        copies: dict[int, torch.Tensor] = {
            index: part.view(values[index].dtype).view(values[index].shape)
            for index, part in zip(order, parts, strict=True)
        }
        return [copies[index] for index in range(len(values))]
