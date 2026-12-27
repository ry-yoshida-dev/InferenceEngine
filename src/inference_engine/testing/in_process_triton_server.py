from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np

from ..array_types import Array
from ..options import Device
from ..runtimes.onnx.model_runtime import OnnxModelRuntime
from ..runtimes.triton.model_repository import TritonModelRepository
from ..runtimes.triton.model_runtime import TritonModelRuntime
from ..runtimes.triton.protocol import TritonProtocol
from .in_process_infer_input import InProcessInferInput
from .in_process_infer_result import InProcessInferResult


class InProcessTritonServer:
    """
    Serves the ONNX models of a Triton model repository in-process with ONNX Runtime, through the calls
    ``TritonModelRuntime`` makes of ``tritonclient``, so code reaching Triton is tested without a server.

    Install ``client_module()`` in place of the ``tritonclient`` module of the protocol, e.g. with pytest
    ``monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())``. Every model loads
    ``<model>/1/model.onnx`` of the repository; the server records the models it runs in ``requests``.
    """

    DATATYPES: ClassVar[dict[type[np.generic], str]] = {
        element_type: datatype for datatype, element_type in TritonModelRuntime.DATATYPES.items()
    }

    def __init__(self, repository: Path, protocol: TritonProtocol, url: str) -> None:
        """
        Parameters
        ----------
        repository : Path
            Root of the Triton model repository.
        protocol : TritonProtocol
            Protocol the clients talk; gRPC clients must ask for JSON metadata, as ``tritonclient.grpc`` needs.
        url : str
            Only URL clients may connect to.
        """
        self.repository: Path = repository
        self.protocol: TritonProtocol = protocol
        self.url: str = url
        self.requests: list[str] = []
        self._models: dict[str, OnnxModelRuntime] = {}

    def client_module(self) -> SimpleNamespace:
        """
        Stand-in for ``tritonclient.http`` or ``tritonclient.grpc``.

        Returns
        -------
        SimpleNamespace
            ``InferenceServerClient``, ``InferInput`` and ``InferRequestedOutput`` reaching this server.
        """
        return SimpleNamespace(
            InferenceServerClient=self._connect, InferInput=InProcessInferInput, InferRequestedOutput=str
        )

    def is_model_ready(self, model_name: str, model_version: str) -> bool:
        """
        Check whether the repository holds a model, at the default version.

        Parameters
        ----------
        model_name : str
            Model name.
        model_version : str
            Model version; only the default, empty, is served.

        Returns
        -------
        bool
            True when the ONNX file of the model exists.
        """
        return model_version == "" and self._path(model_name).is_file()

    def get_model_metadata(self, model_name: str, model_version: str, **options: bool) -> object:
        """
        Describe the inputs and outputs of a model as the Triton JSON metadata does.

        Parameters
        ----------
        model_name : str
            Model name.
        model_version : str
            Model version.
        **options : bool
            ``as_json`` for gRPC.

        Returns
        -------
        object
            Name and data type of every input and output.

        Raises
        ------
        ValueError
            If a gRPC client does not ask for JSON, or an HTTP client passes options.
        """
        expected: dict[str, bool] = {"as_json": True} if self.protocol is TritonProtocol.GRPC else {}
        if options != expected:
            raise ValueError(f"a {self.protocol.value} client must pass {expected}. got {options}")
        model: OnnxModelRuntime = self._model(model_name)
        return {
            "name": model_name,
            "versions": ["1"],
            "inputs": [
                {"name": name, "datatype": self.DATATYPES[element_type]}
                for name, element_type in model.input_types.items()
            ],
            "outputs": [
                {"name": name, "datatype": self.DATATYPES[element_type]}
                for name, element_type in model.output_types.items()
            ],
        }

    def infer(
        self, model_name: str, inputs: Sequence[InProcessInferInput], model_version: str, outputs: Sequence[str]
    ) -> InProcessInferResult:
        """
        Run a model.

        Parameters
        ----------
        model_name : str
            Model name.
        inputs : Sequence[InProcessInferInput]
            Every input of the model, filled with arrays of their declared shape and data type.
        model_version : str
            Model version.
        outputs : Sequence[str]
            Names of the requested outputs.

        Returns
        -------
        InProcessInferResult
            The requested outputs.

        Raises
        ------
        ValueError
            If an input is empty or does not match its declaration.
        """
        if not self.is_model_ready(model_name, model_version):
            raise ValueError(f"the model {model_name!r} is not served.")
        self.requests.append(model_name)
        feed: dict[str, Array] = {}
        for request in inputs:
            if request.data is None or list(request.data.shape) != request.shape:
                raise ValueError(f"the input {request.name!r} does not hold data of shape {request.shape}.")
            if self.DATATYPES.get(request.data.dtype.type) != request.datatype:
                raise ValueError(f"the input {request.name!r} holds {request.data.dtype}, not {request.datatype}.")
            feed[request.name] = request.data
        computed: dict[str, Array] = self._model(model_name).run(feed)
        return InProcessInferResult({name: computed[name] for name in outputs})

    def _connect(self, url: str) -> "InProcessTritonServer":
        if url != self.url:
            raise ConnectionError(f"no Triton server at {url}; this one is at {self.url}.")
        return self

    def _path(self, model_name: str) -> Path:
        return self.repository / model_name / "1" / TritonModelRepository.MODEL_FILE

    def _model(self, model_name: str) -> OnnxModelRuntime:
        if model_name not in self._models:
            self._models[model_name] = OnnxModelRuntime(self._path(model_name), Device.CPU)
        return self._models[model_name]
