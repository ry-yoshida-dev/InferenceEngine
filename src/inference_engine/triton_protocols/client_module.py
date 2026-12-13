from typing import Protocol

from .client import TritonClient
from .infer_input import TritonInferInput


class TritonClientModule(Protocol):
    """
    ``tritonclient.http`` or ``tritonclient.grpc``, which offer the same classes, as far as ``TritonGraphRuntime``
    uses them.

    ``tritonclient`` ships no type information, so its modules are viewed through this protocol. The members keep the
    class names of the modules.
    """

    def InferenceServerClient(self, url: str) -> TritonClient:
        """
        Connect to a server.

        Parameters
        ----------
        url : str
            ``host:port`` of the server, without a scheme.

        Returns
        -------
        TritonClient
            Client of the server.
        """
        ...

    def InferInput(self, name: str, shape: list[int], datatype: str) -> TritonInferInput:
        """
        Declare an input of a request.

        Parameters
        ----------
        name : str
            Input name.
        shape : list[int]
            Input shape.
        datatype : str
            Triton data type, e.g. ``FP32``.

        Returns
        -------
        TritonInferInput
            Input to fill.
        """
        ...

    def InferRequestedOutput(self, name: str) -> object:
        """
        Request an output.

        Parameters
        ----------
        name : str
            Output name.

        Returns
        -------
        object
            Requested output to pass to ``TritonClient.infer``.
        """
        ...
