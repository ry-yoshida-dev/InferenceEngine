from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FixedBatch:
    """
    Runs a model on any number of rows in calls of one batch size, for hardware that prepares anew for every shape.

    Attributes
    ----------
    size : int
        Rows of every call.
    """

    size: int

    def run(
        self,
        inputs: Mapping[str, torch.Tensor],
        model: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """
        Run a model on the rows of its inputs, ``size`` at a time, the last call filled up with zeros.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Inputs of the model, each with the same number of rows, which may be zero.
        model : Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
            Computes every output row from the input row of the same index alone.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output, with one row per input row.

        Raises
        ------
        ValueError
            If the inputs differ in their number of rows, or an output does not have one row per input row.
        """
        counts: dict[str, int] = {name: int(tensor.shape[0]) if tensor.ndim else 0 for name, tensor in inputs.items()}
        if len(set(counts.values())) != 1 or any(tensor.ndim == 0 for tensor in inputs.values()):
            raise ValueError(f"a fixed batch size needs inputs with the same number of rows. got {counts}")
        count: int = next(iter(counts.values()))
        parts: list[dict[str, torch.Tensor]] = []
        for start in range(0, max(count, 1), self.size):
            outputs: dict[str, torch.Tensor] = model(
                {name: self._filled(tensor[start : start + self.size]) for name, tensor in inputs.items()}
            )
            for name, output in outputs.items():
                if output.ndim == 0 or output.shape[0] != self.size:
                    raise ValueError(
                        f"a fixed batch size needs outputs with one row per input row. got shape {tuple(output.shape)} "
                        + f"of the output {name!r} for {self.size} rows."
                    )
            parts.append({name: output[: count - start] for name, output in outputs.items()})
        if len(parts) == 1:
            return parts[0]
        return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}

    def _filled(self, rows: torch.Tensor) -> torch.Tensor:
        missing: int = self.size - int(rows.shape[0])
        return rows if missing == 0 else torch.cat((rows, rows.new_zeros((missing, *rows.shape[1:]))))
