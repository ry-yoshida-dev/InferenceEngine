from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

from ...options import RuntimeKind
from ..models import ExportedModels
from .checkpoint_source import OnnxCheckpointSource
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
            Existing export directory, which gets the record and the companions of the models.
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
        Runtime the models are exported for, which the record records.

        Returns
        -------
        RuntimeKind
            ``ONNX`` or ``TRITON``.
        """
        return self._target.runtime

    def export_checkpoint[ExportedModelsT: ExportedModels](
        self, source: OnnxCheckpointSource[ExportedModelsT]
    ) -> ExportedModelsT:
        """
        Export every model of a checkpoint, then save their companions and, last, the record.

        A record left in the directory by an earlier export is removed before its models are overwritten, so a directory
        with a record always holds the models it describes.

        Parameters
        ----------
        source : OnnxCheckpointSource[ExportedModelsT]
            Checkpoint to export.

        Returns
        -------
        ExportedModelsT
            Exported models, as recorded in the export directory.

        Raises
        ------
        ValueError
            If a role or Triton model name is not a valid name, or ``OnnxExporter.export`` refuses the axes or outputs.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        models: Mapping[str, OnnxModelSource] = source.models()
        model_names: dict[str, str] = {role: self._target.model_name(role) for role in models}
        # Described first, so that a record that cannot be made fails before the models are converted.
        exported_models: ExportedModelsT = source.exported_models(self.runtime, model_names)
        (self._directory / exported_models.FILE_NAME).unlink(missing_ok=True)
        for role, model in models.items():
            self.export_model(role, model)
        source.save_companions(self._directory, self.runtime, model_names)
        exported_models.write(self._directory)
        return exported_models

    def export_model(self, role: str, source: OnnxModelSource) -> str:
        """
        Export one model, for a package that writes its record itself.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint, a directory-safe name such as ``image_encoder``.
        source : OnnxModelSource
            Module to export and what tracing it needs.

        Returns
        -------
        str
            Name to record, by which ``RuntimeSettings.open_model`` finds the model.

        Raises
        ------
        ValueError
            If ``role`` or the Triton model name is not a valid name, or ``OnnxExporter.export`` refuses the axes or
            outputs.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        axes: Mapping[str, Mapping[int, str]] = (
            {name: {0: self.BATCH_AXIS} for name in source.example_inputs}
            if source.dynamic_axes is None
            else source.dynamic_axes
        )
        path: Path = self._target.prepare_path(role, is_batched=source.is_batched)
        self._onnx_exporter.export(source.module, source.example_inputs, source.output_names, axes, path)
        return self._target.model_name(role)
