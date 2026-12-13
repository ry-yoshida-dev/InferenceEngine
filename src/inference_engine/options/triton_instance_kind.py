from enum import StrEnum


class TritonInstanceKind(StrEnum):
    """
    Hardware the instances of a Triton model run on, valued as in ``config.pbtxt``.

    Attributes
    ----------
    AUTO : str
        Every GPU visible to the server when there is one, otherwise the CPU.
    GPU : str
        Every GPU visible to the server.
    CPU : str
        The CPU.
    """

    AUTO = "KIND_AUTO"
    GPU = "KIND_GPU"
    CPU = "KIND_CPU"
