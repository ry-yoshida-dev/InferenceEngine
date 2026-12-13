from collections.abc import Sequence
from typing import Protocol

from ..array_types import Array
from .node_arg import OnnxNodeArg


class OnnxSession(Protocol):
    """
    ONNX Runtime inference session, as far as ``OnnxGraphRuntime`` uses it.

    ONNX Runtime ships no type information, so its session is viewed through this protocol.
    """

    def get_inputs(self) -> Sequence[OnnxNodeArg]:
        """
        List the graph inputs.

        Returns
        -------
        Sequence[OnnxNodeArg]
            Inputs in graph order.
        """
        ...

    def get_outputs(self) -> Sequence[OnnxNodeArg]:
        """
        List the graph outputs.

        Returns
        -------
        Sequence[OnnxNodeArg]
            Outputs in graph order.
        """
        ...

    def get_providers(self) -> list[str]:
        """
        List the execution providers of the session.

        Returns
        -------
        list[str]
            Provider names in priority order.
        """
        ...

    def run(self, output_names: list[str], input_feed: dict[str, Array]) -> Sequence[object]:
        """
        Run the graph.

        Parameters
        ----------
        output_names : list[str]
            Outputs to return.
        input_feed : dict[str, Array]
            Every graph input.

        Returns
        -------
        Sequence[object]
            Outputs in ``output_names`` order.
        """
        ...
