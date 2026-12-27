from abc import ABC, abstractmethod

from ...options import RuntimeKind
from .destination import OnnxDestination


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
    def destination(self, role: str, *, is_batched: bool = True) -> OnnxDestination:
        """
        Prepare the destination of one model.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint, a non-blank directory-safe name such as ``image_encoder``.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests, along which a server may join
            them.

        Returns
        -------
        OnnxDestination
            Name to record and path to export to; its directory exists.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """

    @staticmethod
    def _check_role(role: str) -> None:
        if not role.strip() or "/" in role or "\\" in role or role in {".", ".."}:
            raise ValueError(f"role must be a non-blank name without path separators. got {role!r}")
