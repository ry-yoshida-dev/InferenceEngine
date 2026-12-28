import dataclasses
from pathlib import Path

from .....options import RuntimeKind
from ...target import OnnxExportTarget
from .model_config import TritonModelConfig
from .model_repository import TritonModelRepository


class TritonTarget(OnnxExportTarget):
    """
    Exports every model as ``<prefix>_<role>`` of a Triton model repository.
    """

    def __init__(self, repository: TritonModelRepository, model_name_prefix: str, config: TritonModelConfig) -> None:
        """
        Parameters
        ----------
        repository : TritonModelRepository
            Repository to add the models to.
        model_name_prefix : str
            Prefix of every model name; give each export served by one server its own prefix.
        config : TritonModelConfig
            Serving options of every model; ``max_batch_size`` applies to the batched models only.

        Raises
        ------
        ValueError
            If ``model_name_prefix`` is blank.
        """
        if not model_name_prefix.strip():
            raise ValueError("model_name_prefix must not be blank.")
        self._repository: TritonModelRepository = repository
        self._model_name_prefix: str = model_name_prefix
        self._config: TritonModelConfig = config

    @property
    def runtime(self) -> RuntimeKind:
        """
        Runtime the exported models are loaded with.

        Returns
        -------
        RuntimeKind
            ``TRITON``.
        """
        return RuntimeKind.TRITON

    def model_name(self, role: str) -> str:
        """
        Triton model name of one model.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint.

        Returns
        -------
        str
            ``<prefix>_<role>``.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component.
        """
        self._check_role(role)
        return f"{self._model_name_prefix}_{role}"

    def prepare_path(self, role: str, *, is_batched: bool = True) -> Path:
        """
        Add the model ``<prefix>_<role>`` to the repository.

        Parameters
        ----------
        role : str
            Role of the model in the checkpoint.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests. False serves the model with
            ``max_batch_size`` 0, whatever ``config`` says.

        Returns
        -------
        Path
            The ``model.onnx`` path of its first version.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component, or the model name is not a valid directory name.
        """
        config: TritonModelConfig = self._config if is_batched else dataclasses.replace(self._config, max_batch_size=0)
        return self._repository.add_model(self.model_name(role), config)
