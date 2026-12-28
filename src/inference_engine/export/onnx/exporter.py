from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import torch


@dataclass(frozen=True)
class OnnxExporter:
    """
    Exports a PyTorch module taking keyword tensors to an ONNX model that ``OnnxModelRuntime`` runs.

    Inputs are named after the keyword arguments and keep the order of the example inputs. Weights are saved as external
    data next to the model, so models over 2 GB export too. Every export carries a new ``COREML_CACHE_KEY``, by which
    the model cache of ``CoreMLOptions`` tells it from an earlier export to the same path. Exporting needs ``onnx`` and
    ``onnxscript``.

    Attributes
    ----------
    opset_version : int
        ONNX operator set the model targets; 18 is supported by current ONNX Runtime and TensorRT releases.

    Raises
    ------
    ValueError
        If ``opset_version`` is below 18, the oldest the PyTorch exporter supports.
    """

    COREML_CACHE_KEY: ClassVar[str] = "COREML_CACHE_KEY"
    """Metadata the Core ML provider of ONNX Runtime keys its model cache by, instead of the path of the model."""

    opset_version: int = 18

    def __post_init__(self) -> None:
        if self.opset_version < 18:
            raise ValueError(f"opset_version must be at least 18. got {self.opset_version}")

    def export(
        self,
        module: torch.nn.Module,
        example_inputs: Mapping[str, torch.Tensor],
        output_names: Sequence[str],
        dynamic_axes: Mapping[str, Mapping[int, str]],
        path: Path,
    ) -> None:
        """
        Trace a module on example inputs and save it as an ONNX model.

        Parameters
        ----------
        module : torch.nn.Module
            Module in evaluation mode whose ``forward`` takes the example inputs as keyword arguments.
        example_inputs : Mapping[str, torch.Tensor]
            One tensor per model input, on the device and in the type of the module.
        output_names : Sequence[str]
            Names of the returned tensors, in order.
        dynamic_axes : Mapping[str, Mapping[int, str]]
            Axes of each input whose size may change, by name; axes sharing a name (e.g. ``batch``) must agree. Every
            other axis is fixed to its example size.
        path : Path
            ``.onnx`` file to write; its directory is created when missing.

        Raises
        ------
        ValueError
            If ``path`` is not an ``.onnx`` file, ``dynamic_axes`` names an unknown input or axis, or an example size
            on a dynamic axis is below 2, which the exporter would fix as a constant, the module itself fixes a
            dynamic axis, e.g. with ``int(images.shape[2])``, or it does not return one tensor per output name; nothing
            is written then.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        if path.suffix != ".onnx":
            raise ValueError(f"path must be an .onnx file. got {path}")
        unknown: list[str] = sorted(set(dynamic_axes) - set(example_inputs))
        if unknown:
            raise ValueError(f"dynamic_axes names inputs the module does not take: {unknown}")
        for name, axes in dynamic_axes.items():
            shape: torch.Size = example_inputs[name].shape
            for axis in axes:
                if not 0 <= axis < len(shape) or shape[axis] < 2:
                    raise ValueError(
                        f"dynamic axis {axis} of {name!r} needs an example size of at least 2. got {shape}"
                    )
        for package in ("onnx", "onnxscript"):
            if find_spec(package) is None:
                raise ModuleNotFoundError(
                    f"Exporting to ONNX needs {package}. Install it with: uv pip install 'inference-engine[onnx]' "
                    + "--extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/",
                    name=package,
                )
        dimensions: dict[str, torch.export.Dim] = {
            axis_name: torch.export.Dim(axis_name) for axes in dynamic_axes.values() for axis_name in axes.values()
        }
        dynamic_shapes: dict[str, dict[int, torch.export.Dim] | None] = {
            name: {axis: dimensions[axis_name] for axis, axis_name in dynamic_axes[name].items()}
            if name in dynamic_axes
            else None
            for name in example_inputs
        }
        program: torch.onnx.ONNXProgram | None = torch.onnx.export(
            module.eval(),
            kwargs=dict(example_inputs),
            input_names=list(example_inputs),
            output_names=list(output_names),
            opset_version=self.opset_version,
            dynamo=True,
            dynamic_shapes=dynamic_shapes,
        )
        if program is None:
            raise RuntimeError("PyTorch returned no ONNX program.")
        self._require_dynamic_axes(program, dynamic_axes)
        # PyTorch names the outputs it has names for and says nothing about the others.
        output_count: int = len(program.model.graph.outputs)
        if output_count != len(output_names):
            raise ValueError(
                f"the module returns {output_count} tensors, not one per output name {list(output_names)}."
            )
        program.model.metadata_props[self.COREML_CACHE_KEY] = uuid4().hex
        path.parent.mkdir(parents=True, exist_ok=True)
        program.save(path, external_data=True)

    @staticmethod
    def _require_dynamic_axes(program: torch.onnx.ONNXProgram, dynamic_axes: Mapping[str, Mapping[int, str]]) -> None:
        # PyTorch reports success when tracing turned a dynamic axis into the size of the example.
        fixed: list[str] = [
            f"{model_input.name}[{axis}] ({axis_name}) to {model_input.shape[axis]}"
            for model_input in program.model.graph.inputs
            if model_input.name is not None and model_input.shape is not None
            for axis, axis_name in dynamic_axes.get(model_input.name, {}).items()
            if isinstance(model_input.shape[axis], int)
        ]
        if fixed:
            raise ValueError(
                f"the module fixes axes that must stay dynamic: {', '.join(fixed)}. Its forward turns these sizes into "
                + "constants, e.g. with int() or len()."
            )
