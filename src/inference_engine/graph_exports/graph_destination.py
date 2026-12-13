from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GraphDestination:
    """
    Where one exported graph is written, and the name it is found by when loaded.

    Attributes
    ----------
    name : str
        File name of the graph in the export directory, or its Triton model name; record it to load the graph.
    path : Path
        ``.onnx`` file to export the graph to.
    """

    name: str
    path: Path
