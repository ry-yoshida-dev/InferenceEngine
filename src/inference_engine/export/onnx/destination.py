from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OnnxDestination:
    """
    Where one exported model is written, and the name it is found by when loaded.

    Attributes
    ----------
    name : str
        File name of the model in the export directory, or its Triton model name; record it to load the model.
    path : Path
        ``.onnx`` file to export the model to.
    """

    name: str
    path: Path
