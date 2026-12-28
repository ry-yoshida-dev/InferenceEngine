from abc import ABC, abstractmethod
from pathlib import Path

from ...options import RuntimeKind


class OnnxExportTarget(ABC):
    """
    Where the models of one export go: files that ONNX Runtime runs, or models a Triton server serves.

    A checkpoint is exported as one or more models, each named by its role (e.g. ``image_encoder``); the target
    decides the file or Triton model of each, and ``RuntimeSettings.open_model`` finds it again from the recorded name.
    """

    @property
    @abstractmethod
    def runtime(self) -> RuntimeKind:
        """
        Runtime the exported models are loaded with.

        Returns
        -------
        RuntimeKind
            ``ONNX`` or ``TRITON``.
        """

    @abstractmethod
    def model_name(self, role: str) -> str:
        """
        Name to record of one model, by which ``RuntimeSettings.open_model`` finds it.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint, a non-blank directory-safe name such as ``image_encoder``.

        Returns
        -------
        str
            File name of the model in the export directory, or its Triton model name.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """

    @abstractmethod
    def prepare_path(self, role: str, *, is_batched: bool = True) -> Path:
        """
        Prepare the place of one model.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint, a non-blank directory-safe name such as ``image_encoder``.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests, along which a server may join
            them.

        Returns
        -------
        Path
            ``.onnx`` file to export the model to; its directory exists.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """

    @staticmethod
    def _check_role(role: str) -> None:
        if not role.strip() or "/" in role or "\\" in role or role in {".", ".."}:
            raise ValueError(f"role must be a non-blank name without path separators. got {role!r}")
