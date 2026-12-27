from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import torch

from ...options import RuntimeKind
from ..manifest import ExportManifest
from .checkpoint_source import OnnxCheckpointSource
from .destination import OnnxDestination
from .exporter import OnnxExporter
from .model_source import OnnxModelSource
from .target import OnnxExportTarget


class OnnxCheckpointExporter:
    """
    Exports a whole checkpoint to ONNX, for ONNX Runtime or a Triton server, into a directory that loads by itself.

    ``OnnxExportSettings.exporter`` creates it. A task package describes its checkpoint as an ``OnnxCheckpointSource``
    and gives it to ``export_checkpoint``; it needs no export steps, and no code for either runtime, of its own.
    """

    BATCH_AXIS: ClassVar[str] = "batch"

    def __init__(self, directory: Path, target: OnnxExportTarget, onnx_exporter: OnnxExporter) -> None:
        """
        Parameters
        ----------
        directory : Path
            Existing export directory, which gets the manifest and the companions of the models.
        target : OnnxExportTarget
            Where the models go.
        onnx_exporter : OnnxExporter
            Conversion of a module to ONNX.
        """
        self._directory: Path = directory
        self._target: OnnxExportTarget = target
        self._onnx_exporter: OnnxExporter = onnx_exporter

    @property
    def runtime(self) -> RuntimeKind:
        """
        Runtime the models are exported for, which the manifest records.

        Returns
        -------
        RuntimeKind
            ``ONNX`` or ``TRITON``.
        """
        return self._target.runtime

    def export_checkpoint[ManifestT: ExportManifest](self, source: OnnxCheckpointSource[ManifestT]) -> ManifestT:
        """
        Export every model of a checkpoint, then save their companions and, last, the manifest.

        Parameters
        ----------
        source : OnnxCheckpointSource[ManifestT]
            Checkpoint to export.

        Returns
        -------
        ManifestT
            Manifest saved in the export directory.

        Raises
        ------
        ValueError
            If a role or Triton model name is not a valid name, or ``OnnxExporter.export`` refuses the axes.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        model_names: dict[str, str] = {role: self.export_model(role, model) for role, model in source.models().items()}
        source.save_companions(self._directory, self.runtime, model_names)
        manifest: ManifestT = source.manifest(self.runtime, model_names)
        manifest.write(self._directory)
        return manifest

    def export_model(self, role: str, source: OnnxModelSource) -> str:
        """
        Export one model, for a package that writes its manifest itself.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint, a directory-safe name such as ``image_encoder``.
        source : OnnxModelSource
            Module to export and what tracing it needs.

        Returns
        -------
        str
            Name to record in the manifest, by which ``RuntimeSettings.open_model`` finds the model.

        Raises
        ------
        ValueError
            If ``role`` or the Triton model name is not a valid name, or ``OnnxExporter.export`` refuses the axes.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        axes: Mapping[str, Mapping[int, str]] = (
            {name: {0: self.BATCH_AXIS} for name in source.example_inputs}
            if source.dynamic_axes is None
            else source.dynamic_axes
        )
        destination: OnnxDestination = self._target.destination(role, is_batched=source.is_batched)
        self._onnx_exporter.export(source.module, source.example_inputs, source.output_names, axes, destination.path)
        return destination.name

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
        Export one model: the former form of ``export_model``, kept until every task package has moved.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint.
        module : torch.nn.Module
            ``OnnxModelSource.module``.
        example_inputs : Mapping[str, torch.Tensor]
            ``OnnxModelSource.example_inputs``.
        output_names : Sequence[str]
            ``OnnxModelSource.output_names``.
        dynamic_axes : Mapping[str, Mapping[int, str]] | None
            ``OnnxModelSource.dynamic_axes``.
        is_batched : bool
            ``OnnxModelSource.is_batched``.

        Returns
        -------
        str
            Name to record in the manifest.
        """
        return self.export_model(
            role,
            OnnxModelSource(
                module=module,
                example_inputs=example_inputs,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                is_batched=is_batched,
            ),
        )
