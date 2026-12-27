from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path

from ...options import RuntimeKind
from ..manifest import ExportManifest
from .model_source import OnnxModelSource


class OnnxCheckpointSource[ManifestT: ExportManifest](ABC):
    """
    A loaded checkpoint as ``OnnxCheckpointExporter`` needs it: its models, and what is saved with them.

    A task package describes its checkpoints with a subclass and writes no export steps of its own.
    """

    @abstractmethod
    def models(self) -> Mapping[str, OnnxModelSource]:
        """
        Every model to export.

        Returns
        -------
        Mapping[str, OnnxModelSource]
            Models by role, a directory-safe name such as ``image_encoder``.
        """

    @abstractmethod
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ManifestT:
        """
        Describe the export, for loading it again.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role, by which ``RuntimeSettings.open_model`` finds it.

        Returns
        -------
        ManifestT
            Manifest, which the exporter writes.
        """

    @abstractmethod
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save what loading the export needs besides its models and manifest, such as an image processor, if anything.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.
        """
