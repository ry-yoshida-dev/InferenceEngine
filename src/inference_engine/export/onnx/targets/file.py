from pathlib import Path

from ....options import RuntimeKind
from ..destination import OnnxDestination
from ..target import OnnxExportTarget


class OnnxFileTarget(OnnxExportTarget):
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

    def destination(self, role: str, *, is_batched: bool = True) -> OnnxDestination:
        """
        Prepare ``<role>.onnx`` in the export directory.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint.
        is_batched : bool
            Ignored: requests are never joined in this process.

        Returns
        -------
        OnnxDestination
            The file name, recorded relative to the export directory, and its path.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """
        self._check_role(role)
        self._directory.mkdir(parents=True, exist_ok=True)
        name: str = f"{role}.onnx"
        return OnnxDestination(name=name, path=self._directory / name)
