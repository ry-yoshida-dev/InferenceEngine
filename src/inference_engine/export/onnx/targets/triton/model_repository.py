from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from .model_config import TritonModelConfig


@dataclass(frozen=True)
class TritonModelRepository:
    """
    Directory a Triton Inference Server loads ONNX models from, laid out as ``<model>/config.pbtxt`` and
    ``<model>/<version>/model.onnx``.

    Attributes
    ----------
    root : Path
        Repository directory, passed to the server as ``--model-repository``.
    """

    CONFIG_FILE: ClassVar[str] = "config.pbtxt"
    MODEL_FILE: ClassVar[str] = "model.onnx"

    root: Path

    def add_model(self, model_name: str, config: TritonModelConfig, version: int = 1) -> Path:
        """
        Write the configuration of a model and return where its ONNX file goes.

        Export the model to the returned path, e.g. with ``OnnxExporter``; its external weights are saved next to it,
        where the server finds them.

        Parameters
        ----------
        model_name : str
            Name the server serves the model under, used as its directory name.
        config : TritonModelConfig
            Serving options.
        version : int
            Version of the model, from 1.

        Returns
        -------
        Path
            ``model.onnx`` path of the version; its directory is created.

        Raises
        ------
        ValueError
            If ``model_name`` is blank, is not a single path component or holds a quote, a backslash or a control
            character, which ``config.pbtxt`` would need escaped, or ``version`` is not positive.
        """
        if not model_name.strip() or Path(model_name).name != model_name or model_name in {".", ".."}:
            raise ValueError(f"model_name must be a non-blank directory name. got {model_name!r}")
        if '"' in model_name or "\\" in model_name or not model_name.isprintable():
            raise ValueError(f"model_name must not hold quotes, backslashes or control characters. got {model_name!r}")
        if version <= 0:
            raise ValueError(f"version must be positive. got {version}")
        model_directory: Path = self.root / model_name
        version_directory: Path = model_directory / str(version)
        version_directory.mkdir(parents=True, exist_ok=True)
        (model_directory / self.CONFIG_FILE).write_text(config.render(model_name), encoding="utf-8")
        return version_directory / self.MODEL_FILE
