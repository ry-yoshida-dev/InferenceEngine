import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import ClassVar, Self

from ..options import RuntimeKind
from .manifest_file import ExportManifestFile


@dataclass(frozen=True, kw_only=True)
class ExportManifest:
    """
    What an export directory records next to its models, the base of the manifest of every task package.

    A subclass is a frozen dataclass that names its file and declares its fields; reading, writing and the checks of
    the recorded models are inherited. Fields are JSON values, enums of them, or dataclasses of them, and a field with
    a default may be missing from the file.

    Attributes
    ----------
    runtime : RuntimeKind
        ``ONNX`` when the models are files of the directory, ``TRITON`` when they are served by Triton.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a model name is blank.
    """

    MANIFEST_FILE: ClassVar[str]
    """File name of the manifest within an export directory."""

    EXPORT_KIND: ClassVar[str]
    """What the directory is an export of, for error messages (e.g. ``"detector"``)."""

    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = "model_repository"
    """Directory of the Triton model repository within an export directory."""

    runtime: RuntimeKind

    def __post_init__(self) -> None:
        if self.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"an export holds models for ONNX Runtime or Triton. got {self.runtime}")
        # Names read from a mapping are checked to be strings only after this, by DataclassInitializer.
        blank: list[str] = [role for role, name in self.recorded_models().items() if not str(name).strip()]
        if blank:
            raise ValueError(f"model names must not be blank: {blank}")

    def recorded_models(self) -> Mapping[str, str]:
        """
        Name of every model of the export, as its export target recorded it.

        Returns
        -------
        Mapping[str, str]
            File names or Triton model names, by the role of the model.

        Raises
        ------
        NotImplementedError
            If the subclass does not override this method.
        """
        return self.recorded_graphs()

    def recorded_graphs(self) -> Mapping[str, str]:
        """
        Name of every model of the export: the former name of ``recorded_models``, which new subclasses override.

        Returns
        -------
        Mapping[str, str]
            File names or Triton model names, by the role of the model.

        Raises
        ------
        NotImplementedError
            If the subclass overrides neither method.
        """
        raise NotImplementedError(f"{type(self).__name__} must override recorded_models.")

    def check_runtime(self, runtime: RuntimeKind, directory: Path) -> None:
        """
        Refuse to load the export with another runtime than it was made for.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the settings ask for.
        directory : Path
            Export directory, named by the error.

        Raises
        ------
        ValueError
            If the export was made for another runtime.
        """
        if self.runtime is not runtime:
            raise ValueError(
                f"{directory} was exported for runtime {self.runtime}, not {runtime}; "
                + "export the checkpoint again for this runtime."
            )

    @classmethod
    def read(cls, directory: Path) -> Self:
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        Self
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        KeyError
            If a value is missing.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown, a value belongs to no field or a value is invalid.
        """
        return ExportManifestFile.read(directory, cls.MANIFEST_FILE, cls.EXPORT_KIND).build(cls)

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        document: str = json.dumps(dataclasses.asdict(self), indent=2, default=self._enum_value)
        (directory / self.MANIFEST_FILE).write_text(document + "\n", encoding="utf-8")

    @staticmethod
    def _enum_value(value: object) -> object:
        if isinstance(value, Enum):
            return value.value
        raise TypeError(f"a manifest holds JSON values and enums of them. got {value!r}")
