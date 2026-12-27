from abc import ABC, abstractmethod

from ..options import RuntimeKind
from .destination import GraphDestination


class GraphExportTarget(ABC):
    """
    Where the graphs of one export go: files that ONNX Runtime runs, or models a Triton server serves.

    A model is exported as a few graphs, each named by its role (e.g. ``image_encoder``); the target decides the
    file or model of each, and ``RuntimeSettings.open_graph`` finds it again from the recorded name.
    """

    @property
    @abstractmethod
    def runtime(self) -> RuntimeKind:
        """
        Runtime the exported graphs are loaded with.

        Returns
        -------
        RuntimeKind
            ``ONNX`` or ``TRITON``.
        """

    @abstractmethod
    def destination(self, role: str, *, is_batched: bool = True) -> GraphDestination:
        """
        Prepare the destination of one graph.

        Parameters
        ----------
        role : str
            Role of the graph in the model, a non-blank directory-safe name such as ``image_encoder``.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests, along which a server may join
            them.

        Returns
        -------
        GraphDestination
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
