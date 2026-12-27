from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..options import RuntimeKind
from ..runtimes.triton import TritonModelConfig, TritonModelRepository
from .manifest import ExportManifest
from .onnx_file_target import OnnxFileTarget
from .target import GraphExportTarget
from .triton_repository_target import TritonRepositoryTarget

if TYPE_CHECKING:
    from .exporter import GraphExporter


@dataclass(frozen=True, kw_only=True)
class GraphExportSettings:
    """
    How a checkpoint is exported, the same for every task package; what is exported is the task's own settings.

    Attributes
    ----------
    runtime : RuntimeKind
        ``ONNX`` writes files that ONNX Runtime opens, ``TRITON`` a model repository that a Triton server serves.
    triton_model_name_prefix : str | None
        Prefix of the Triton model names, ``<prefix>_<role>``, which must be unique on one server. None takes the last
        component of the name or path of the exported weights, without the suffix of a local file.
    triton_model : TritonModelConfig
        Serving options of the Triton models. Graphs whose first axis is not a batch of requests always get
        ``max_batch_size`` 0.
    opset_version : int
        ONNX operator set the graphs target.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH``, which runs checkpoints, or ``triton_model_name_prefix`` is blank.
    """

    runtime: RuntimeKind = RuntimeKind.ONNX
    triton_model_name_prefix: str | None = None
    triton_model: TritonModelConfig = field(default_factory=TritonModelConfig)
    opset_version: int = 18

    def __post_init__(self) -> None:
        if self.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"graphs are exported for ONNX Runtime or Triton. got {self.runtime}")
        if self.triton_model_name_prefix is not None and not self.triton_model_name_prefix.strip():
            raise ValueError("triton_model_name_prefix must not be blank.")

    def target(self, directory: Path, source_weights: str) -> GraphExportTarget:
        """
        Place the graphs of one export.

        Parameters
        ----------
        directory : Path
            Export directory. Triton models go into its ``ExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        source_weights : str
            Name or path of the exported weights.

        Returns
        -------
        GraphExportTarget
            Target choosing the file or Triton model of every graph.
        """
        if self.runtime is RuntimeKind.ONNX:
            return OnnxFileTarget(directory)
        return TritonRepositoryTarget(
            TritonModelRepository(directory / ExportManifest.TRITON_REPOSITORY_DIRECTORY),
            self._default_prefix(source_weights)
            if self.triton_model_name_prefix is None
            else self.triton_model_name_prefix,
            self.triton_model,
        )

    def exporter(self, directory: Path, source_weights: str) -> GraphExporter:
        """
        Start the export of one checkpoint.

        Parameters
        ----------
        directory : Path
            Export directory; created when missing.
        source_weights : str
            Name or path of the exported weights.

        Returns
        -------
        GraphExporter
            Exporter writing every graph where ``target`` places it.
        """
        # Imported here because exporting needs torch, which settings do not.
        from ..runtimes.onnx.exporter import OnnxExporter
        from .exporter import GraphExporter

        directory.mkdir(parents=True, exist_ok=True)
        return GraphExporter(self.target(directory, source_weights), OnnxExporter(self.opset_version))

    @staticmethod
    def _default_prefix(source_weights: str) -> str:
        weights: Path = Path(source_weights).expanduser()
        # Only a file has a suffix to drop: the dot of a repository id such as ``org/model-1.5`` belongs to its name.
        return weights.stem if weights.is_file() else weights.name
