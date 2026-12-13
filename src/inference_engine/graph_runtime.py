from abc import ABC, abstractmethod
from collections.abc import Mapping

from .array_types import Array


class GraphRuntime(ABC):
    """
    Executes one model graph that takes and returns named arrays, whatever framework runs it.

    Callers prepare the inputs and read the outputs by name only, so the same pre-processing and post-processing serve
    a PyTorch module, an in-process ONNX graph or a model on a Triton server. Subclasses run the graph; the inputs are
    checked here.
    """

    @property
    @abstractmethod
    def input_names(self) -> tuple[str, ...]:
        """
        Names of the inputs the graph takes, every one required.

        Returns
        -------
        tuple[str, ...]
            Input names in graph order.
        """

    @property
    @abstractmethod
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs the graph returns.

        Returns
        -------
        tuple[str, ...]
            Output names in graph order.
        """

    def run(self, inputs: Mapping[str, Array]) -> dict[str, Array]:
        """
        Run the graph.

        Parameters
        ----------
        inputs : Mapping[str, Array]
            Exactly the inputs of ``input_names``; each runtime converts them to the element type the graph expects.

        Returns
        -------
        dict[str, Array]
            Every output of ``output_names``, in that order, on the CPU.

        Raises
        ------
        ValueError
            If an input is missing or not taken by the graph.
        """
        missing: list[str] = [name for name in self.input_names if name not in inputs]
        unexpected: list[str] = sorted(set(inputs) - set(self.input_names))
        if missing or unexpected:
            raise ValueError(
                f"the graph takes the inputs {list(self.input_names)}. missing {missing}, unexpected {unexpected}"
            )
        return self._run({name: inputs[name] for name in self.input_names})

    def select_inputs(self, features: Mapping[str, Array]) -> dict[str, Array]:
        """
        Pick the inputs of the graph out of a larger mapping, such as the full output of a tokenizer.

        Parameters
        ----------
        features : Mapping[str, Array]
            Features containing every input of ``input_names``, and possibly others.

        Returns
        -------
        dict[str, Array]
            The inputs of ``input_names``.

        Raises
        ------
        ValueError
            If an input of the graph is missing from ``features``.
        """
        missing: list[str] = [name for name in self.input_names if name not in features]
        if missing:
            raise ValueError(f"the graph inputs {missing} are missing. got {sorted(features)}")
        return {name: features[name] for name in self.input_names}

    @abstractmethod
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        """
        Run the graph on checked inputs.

        Parameters
        ----------
        inputs : dict[str, Array]
            Exactly the inputs of ``input_names``, in that order.

        Returns
        -------
        dict[str, Array]
            Every output of ``output_names``, in that order, on the CPU.
        """
