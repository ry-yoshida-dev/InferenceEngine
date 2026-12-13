import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

from ..options import RuntimeKind

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


@dataclass(frozen=True)
class ExportManifestFile:
    """
    The JSON object an export directory records next to its graphs, read with typed accessors.

    Task packages keep their own manifest dataclass, with the fields their models need, and read and write it
    through this file: a missing file, a value of the wrong type or a missing key raise the same errors everywhere.
    Enums are written as their values.

    Attributes
    ----------
    path : Path
        JSON file read.
    values : Mapping[str, object]
        Its top-level object.
    """

    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = "model_repository"

    path: Path
    values: Mapping[str, object]

    @classmethod
    def read(cls, directory: Path, file_name: str, export_kind: str) -> "ExportManifestFile":
        """
        Read the manifest of an export directory.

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

    @staticmethod
    def write(directory: Path, file_name: str, manifest: "DataclassInstance") -> None:
        """
        Save a manifest dataclass into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        file_name : str
            Manifest file name within ``directory``.
        manifest : DataclassInstance
            Manifest whose fields are JSON values or enums of them.
        """
        values: dict[str, object] = {
            name: value.value if isinstance(value, Enum) else value
            for name, value in dataclasses.asdict(manifest).items()
        }
        (directory / file_name).write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def require_graphs(runtime: RuntimeKind, graph_names: Mapping[str, str]) -> None:
        """
        Check what every manifest records of its graphs.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the graphs were exported for.
        graph_names : Mapping[str, str]
            Recorded graph names (file names or Triton model names), by field name.

        Raises
        ------
        ValueError
            If ``runtime`` is ``PYTORCH`` or a graph name is blank.
        """
        if runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"an export holds graphs for ONNX Runtime or Triton. got {runtime}")
        blank: list[str] = [field for field, name in graph_names.items() if not name.strip()]
        if blank:
            raise ValueError(f"graph names must not be blank: {blank}")

    def has(self, key: str) -> bool:
        """
        Whether a key is recorded, for keys added after earlier exports.

        Parameters
        ----------
        key : str
            Field name.

        Returns
        -------
        bool
            True when present.
        """
        return key in self.values

    def string(self, key: str) -> str:
        """
        Read a string.

        Parameters
        ----------
        key : str
            Field name.

        Returns
        -------
        str
            Recorded value.

        Raises
        ------
        KeyError
            If the key is missing.
        TypeError
            If the value is not a string.
        """
        return self._typed(key, str)

    def integer(self, key: str) -> int:
        """
        Read an integer; booleans are rejected.

        Parameters
        ----------
        key : str
            Field name.

        Returns
        -------
        int
            Recorded value.

        Raises
        ------
        KeyError
            If the key is missing.
        TypeError
            If the value is not an integer.
        """
        return self._typed(key, int)

    def number(self, key: str) -> float:
        """
        Read a number, written by JSON as an integer when it has no fraction.

        Parameters
        ----------
        key : str
            Field name.

        Returns
        -------
        float
            Recorded value.

        Raises
        ------
        KeyError
            If the key is missing.
        TypeError
            If the value is not a number.
        """
        value: object = self.values.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        return self._typed(key, float)

    def enum[EnumT: Enum](self, key: str, enum_type: type[EnumT]) -> EnumT:
        """
        Read an enum member written as its string value.

        Parameters
        ----------
        key : str
            Field name.
        enum_type : type[EnumT]
            Enum to read.

        Returns
        -------
        EnumT
            Recorded member.

        Raises
        ------
        KeyError
            If the key is missing.
        TypeError
            If the value is not a string.
        ValueError
            If the value is not a member of ``enum_type``.
        """
        return enum_type(self._typed(key, str))

    def _typed[ValueT](self, key: str, value_type: type[ValueT]) -> ValueT:
        if key not in self.values:
            raise KeyError(f"{self.path} lacks {key!r}.")
        value: object = self.values[key]
        if not isinstance(value, value_type) or isinstance(value, bool):
            raise TypeError(f"{key} in {self.path} must be {value_type.__name__}. got {value!r}")
        return value
