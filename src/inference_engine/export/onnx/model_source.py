from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, kw_only=True, eq=False)
class OnnxModelSource:
    """
    One PyTorch module to export to ONNX, with what tracing it needs.

    Attributes
    ----------
    module : torch.nn.Module
        Module whose ``forward`` takes the example inputs as keyword arguments; it is put in evaluation mode.
    example_inputs : Mapping[str, torch.Tensor]
        One tensor per input, on the device and in the type of the module.
    output_names : Sequence[str]
        Names of the returned tensors, in order.
    dynamic_axes : Mapping[str, Mapping[int, str]] | None
        Axes of each input whose size may change, as ``OnnxExporter.export`` takes them. None makes the first axis of
        every input the batch, and fixes the others.
    is_batched : bool
        Whether the first axis of every input and output is a batch of requests, along which Triton may join them.
        False for models such as the memory attention of a video model.
    """

    module: torch.nn.Module
    example_inputs: Mapping[str, torch.Tensor]
    output_names: Sequence[str]
    dynamic_axes: Mapping[str, Mapping[int, str]] | None = None
    is_batched: bool = True
