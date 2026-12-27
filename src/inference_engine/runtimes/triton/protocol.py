from enum import StrEnum


class TritonProtocol(StrEnum):
    """
    Protocol a Triton Inference Server client talks, valued by its ``tritonclient`` sub-package.

    Attributes
    ----------
    HTTP : str
        HTTP/REST, by default on port 8000. Needs ``tritonclient[http]``.
    GRPC : str
        gRPC, by default on port 8001; usually faster for large tensors. Needs ``tritonclient[grpc]``.
    """

    HTTP = "http"
    GRPC = "grpc"

    @property
    def client_module(self) -> str:
        """
        Module of ``tritonclient`` implementing this protocol.

        Returns
        -------
        str
            Importable module name, e.g. ``tritonclient.http``.
        """
        return f"tritonclient.{self.value}"
