import dataclasses

from ....options import RuntimeKind
from ....runtimes.triton.model_config import TritonModelConfig
from ....runtimes.triton.model_repository import TritonModelRepository
from ..destination import OnnxDestination
from ..target import OnnxExportTarget


class TritonRepositoryTarget(OnnxExportTarget):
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

    def destination(self, role: str, *, is_batched: bool = True) -> OnnxDestination:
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
        OnnxDestination
            The Triton model name and the ``model.onnx`` path of its first version.

        Raises
        ------
        ValueError
            If ``role`` is blank or not a single path component, or the model name is not a valid directory name.
        """
        self._check_role(role)
        name: str = f"{self._model_name_prefix}_{role}"
        config: TritonModelConfig = self._config if is_batched else dataclasses.replace(self._config, max_batch_size=0)
        return OnnxDestination(name=name, path=self._repository.add_model(name, config))
