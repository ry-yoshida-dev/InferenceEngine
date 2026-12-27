from collections.abc import Mapping, Sequence
from typing import ClassVar

import torch

from ..options import RuntimeKind
from ..runtimes.onnx.exporter import OnnxExporter
from .destination import GraphDestination
from .target import GraphExportTarget


class GraphExporter:
    """
    Exports the graphs of one checkpoint, each named by its role, for ONNX Runtime or Triton.

    A task package calls ``export`` for every graph of its model and records the returned names in its
    ``ExportManifest``; it needs no code of its own for either runtime.
    """

    BATCH_AXIS: ClassVar[str] = "batch"

    def __init__(self, target: GraphExportTarget, onnx_exporter: OnnxExporter) -> None:
        """
        Parameters
        ----------
        target : GraphExportTarget
            Where the graphs go; ``GraphExportSettings.exporter`` chooses it from the settings.
        onnx_exporter : OnnxExporter
            Conversion of a module to ONNX.
        """
        self._target: GraphExportTarget = target
        self._onnx_exporter: OnnxExporter = onnx_exporter

    @property
    def runtime(self) -> RuntimeKind:
        """
        Runtime the graphs are exported for, which the manifest records.

        Returns
        -------
        RuntimeKind
            ``ONNX`` or ``TRITON``.
        """
        return self._target.runtime

    def export(
        self,
        role: str,
        module: torch.nn.Module,
        example_inputs: Mapping[str, torch.Tensor],
        output_names: Sequence[str],
        dynamic_axes: Mapping[str, Mapping[int, str]] | None = None,
        *,
        is_batched: bool = True,
    ) -> str:
        """
        Export one graph.

        Parameters
        ----------
        role : str
            Role of the graph in the model, a directory-safe name such as ``image_encoder``.
        module : torch.nn.Module
            Module whose ``forward`` takes the example inputs as keyword arguments; it is put in evaluation mode.
        example_inputs : Mapping[str, torch.Tensor]
            One tensor per graph input, on the device and in the type of the module.
        output_names : Sequence[str]
            Names of the returned tensors, in order.
        dynamic_axes : Mapping[str, Mapping[int, str]] | None
            Axes of each input whose size may change, as ``OnnxExporter.export`` takes them. None makes the first axis
            of every input the batch, and fixes the others.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests, along which Triton may join
            them. False for graphs such as the memory attention of a video model.

        Returns
        -------
        str
            Name to record in the manifest, by which ``RuntimeSettings.open_graph`` finds the graph.

        Raises
        ------
        ValueError
            If ``role`` or the Triton model name is not a valid name, or ``OnnxExporter.export`` refuses the axes.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        axes: Mapping[str, Mapping[int, str]] = (
            {name: {0: self.BATCH_AXIS} for name in example_inputs} if dynamic_axes is None else dynamic_axes
        )
        destination: GraphDestination = self._target.destination(role, is_batched=is_batched)
        self._onnx_exporter.export(module, example_inputs, output_names, axes, destination.path)
        return destination.name
