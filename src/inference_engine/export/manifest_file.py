import json
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import NoneType
from typing import ClassVar, cast, get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class ExportManifestFile:
    """
    The JSON object an export directory records next to its models, from which a manifest dataclass is built.

    ``ExportManifest.read`` builds the manifest of a task package from the whole object. A package recording a nested
    object whose dataclass depends on another field, such as the model configuration of one of several backends, builds
    it from an instance made of that object.

    Attributes
    ----------
    path : Path
        JSON file read, named by every error.
    values : Mapping[str, object]
        Its top-level object, or one nested in it.
    """

    JSON_TYPES: ClassVar[frozenset[type]] = frozenset({str, int, float, bool, dict, list})
    """Types a JSON value is read as; a tuple is recorded as a list."""

    path: Path
    values: Mapping[str, object]

    @classmethod
    def read(cls, directory: Path, file_name: str, export_kind: str) -> "ExportManifestFile":
        """
        Read the manifest file of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.
        file_name : str
            Manifest file name within ``directory``.
        export_kind : str
            What the directory should be an export of, for the error message (e.g. ``"detector"``).

        Returns
        -------
        ExportManifestFile
            Recorded values.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        TypeError
            If the file does not hold a JSON object.
        """
        path: Path = directory / file_name
        if not path.is_file():
            raise FileNotFoundError(f"no {export_kind} export in {directory}: {file_name} is missing.")
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError(f"{path} must hold a JSON object.")
        return cls(path=path, values=cast(dict[str, object], document))

    def build[RecordT](self, record_type: type[RecordT]) -> RecordT:
        """
        Build a dataclass from the recorded values with ``DataclassInitializer``.

        Enums are read from their values, and fields with a default may be missing, so a field added to a manifest
        with a default still reads earlier exports.

        Parameters
        ----------
        record_type : type[RecordT]
            Dataclass whose fields are named as the recorded values.

        Returns
        -------
        RecordT
            The dataclass.

        Raises
        ------
        KeyError
            If values of fields without a default are missing.
        TypeError
            If a value has the wrong type, or ``record_type`` is not a dataclass.
        ValueError
            If an enum value is unknown, a value belongs to no field, such as one a newer version recorded, or the
            dataclass refuses a value.
        """
        if not is_dataclass(record_type):
            raise TypeError(f"{record_type.__name__} is not a dataclass.")
        required: list[str] = [
            field.name
            for field in fields(record_type)
            if field.init and field.default is MISSING and field.default_factory is MISSING
        ]
        missing: list[str] = [name for name in required if name not in self.values]
        if missing:
            raise KeyError(f"{self.path} lacks {missing}.")
        hints: dict[str, object] = get_type_hints(record_type)
        values: dict[str, object] = {
            name: self._checked(name, value, hints.get(name)) for name, value in self.values.items()
        }
        # Imported here because it loads OmegaConf, most of the import time of this package.
        from dataclass_initializer import DataclassInitializer

        # The checks of the dataclass know neither the file nor that the values came from one.
        try:
            return DataclassInitializer.build(cast(type[RecordT], record_type), values)
        except TypeError as error:
            raise TypeError(f"{self.path}: {error}") from error
        except ValueError as error:
            raise ValueError(f"{self.path}: {error}") from error

    def _checked(self, name: str, value: object, hint: object) -> object:
        # The type is checked before the dataclass is built, since the dataclass's own checks run before those of
        # DataclassInitializer and would fail with an unrelated error. The elements of containers are left to it.
        alternatives: tuple[object, ...] = get_args(hint)
        expected: object = hint
        if NoneType in alternatives and len(alternatives) == 2:
            if value is None:
                return None
            expected = next(alternative for alternative in alternatives if alternative is not NoneType)
        # JSON does not distinguish 2.0 from 2.
        if expected is float and type(value) is int:
            return float(value)
        recorded_type: type | None = self._recorded_type(expected)
        # Exact types are compared because bool is a subclass of int.
        if recorded_type is not None and type(value) is not recorded_type:
            raise TypeError(f"{name} in {self.path} must be {recorded_type.__name__}. got {value!r}")
        return value

    def _recorded_type(self, expected: object) -> type | None:
        if isinstance(expected, type) and issubclass(expected, Enum):
            value: object = next(iter(expected)).value
            return type(value)
        if isinstance(expected, type) and is_dataclass(cast(type[object], expected)):
            return dict
        container: object = cast(object, get_origin(expected)) or expected
        if container is tuple:
            return list
        return next((json_type for json_type in self.JSON_TYPES if json_type is container), None)
