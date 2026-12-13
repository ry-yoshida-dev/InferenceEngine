from collections.abc import Sequence
from typing import Protocol

from .infer_input import TritonInferInput
from .infer_result import TritonInferResult


class TritonClient(Protocol):
    """
    Triton Inference Server client of either protocol, as far as ``TritonGraphRuntime`` uses it.

    ``tritonclient`` ships no type information, so its clients are viewed through this protocol.
    """

    def is_model_ready(self, model_name: str, model_version: str) -> bool:
        """
        Check whether the server can run a model.

        Parameters
        ----------
        model_name : str
            Model name in the repository of the server.
        model_version : str
            Model version; empty for the version the server's policy picks.

        Returns
        -------
        bool
            True when the model is loaded and ready.
        """
        ...

    def get_model_metadata(self, model_name: str, model_version: str, **options: bool) -> object:
        """
        Read the inputs and outputs of a model.

        Parameters
        ----------
        model_name : str
            Model name in the repository of the server.
        model_version : str
            Model version; empty for the version the server's policy picks.
        **options : bool
            Protocol-specific flags, e.g. ``as_json`` for gRPC.

        Returns
        -------
        object
            JSON object whose ``inputs`` and ``outputs`` list tensors with a ``name`` and a ``datatype``.
        """
        ...

    def infer(
        self,
        model_name: str,
        inputs: Sequence[TritonInferInput],
        model_version: str,
        outputs: Sequence[object],
    ) -> TritonInferResult:
        """
        Run a model.

        Parameters
        ----------
        model_name : str
            Model name in the repository of the server.
        inputs : Sequence[TritonInferInput]
            Every input of the model.
        model_version : str
            Model version; empty for the version the server's policy picks.
        outputs : Sequence[object]
            Requested outputs, made by ``TritonClientModule.InferRequestedOutput``.

        Returns
        -------
        TritonInferResult
            Response holding the requested outputs.
        """
        ...
