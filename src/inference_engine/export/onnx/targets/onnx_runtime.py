from pathlib import Path

from ....options import RuntimeKind
from ..target import OnnxExportTarget


class OnnxRuntimeTarget(OnnxExportTarget):
    """
    Exports every model as ``<role>.onnx`` into one directory, with its external weights, for ONNX Runtime.
    """

    def __init__(self, directory: Path) -> None:
        """
        Parameters
        ----------
        directory : Path
            Export directory; created when a model is prepared.
        """
        self._directory: Path = directory

    @property
    def runtime(self) -> RuntimeKind:
        """
        Runtime the exported models are loaded with.

        Returns
        -------
        RuntimeKind
            ``ONNX``.
        """
        return RuntimeKind.ONNX

    def model_name(self, role: str) -> str:
        """
        File name of one model, relative to the export directory.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint.

        Returns
        -------
        str
            ``<role>.onnx``.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """
        self._check_role(role)
        return f"{role}.onnx"

    def prepare_path(self, role: str, *, is_batched: bool = True) -> Path:
        """
        Create the export directory for ``<role>.onnx``.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint.
        is_batched : bool
            Ignored: requests are never joined in this process.

        Returns
        -------
        Path
            The file in the export directory.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """
        path: Path = self._directory / self.model_name(role)
        self._directory.mkdir(parents=True, exist_ok=True)
        return path
