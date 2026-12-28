from collections.abc import Mapping, Sequence
from importlib import import_module
from threading import local
from typing import ClassVar, cast

import numpy as np

from ...array_types import Array
from ..model_runtime import ModelRuntime
from .library_types import TritonClient, TritonClientModule, TritonInferInput, TritonInferResult
from .protocol import TritonProtocol


class TritonModelRuntime(ModelRuntime):
    """
    Runs a model served by a Triton Inference Server, over HTTP or gRPC.

    The inputs and outputs are read from the model metadata of the server when connecting, and inputs are converted to
    the data type each model input declares, so callers pass what their pre-processing produces, as with
    ``OnnxModelRuntime``. ``tritonclient`` is an optional dependency, imported only when connecting. Its clients may be
    used by one thread only, so every thread calling the model gets a client of its own.
    """

    DATATYPES: ClassVar[dict[str, type[np.generic]]] = {
        "FP32": np.float32,
        "FP16": np.float16,
        "FP64": np.float64,
        "INT64": np.int64,
        "INT32": np.int32,
        "INT16": np.int16,
        "INT8": np.int8,
        "UINT64": np.uint64,
        "UINT32": np.uint32,
        "UINT16": np.uint16,
        "UINT8": np.uint8,
        "BOOL": np.bool_,
    }

    def __init__(
        self,
        url: str,
        model_name: str,
        protocol: TritonProtocol = TritonProtocol.HTTP,
        model_version: str = "",
    ) -> None:
        """
        Connect to a model of a server and read its inputs and outputs.

        Parameters
        ----------
        url : str
            ``host:port`` of the server, without a scheme, e.g. ``localhost:8000`` for HTTP or ``localhost:8001`` for
            gRPC.
        model_name : str
            Model name in the repository of the server.
        protocol : TritonProtocol
            Protocol to talk.
        model_version : str
            Model version; empty for the version the server's policy picks.

        Raises
        ------
        ValueError
            If ``url`` or ``model_name`` is blank.
        ModuleNotFoundError
            If ``tritonclient`` with the extra of ``protocol`` is not installed.
        RuntimeError
            If the model is not ready on the server.
        TypeError
            If the metadata is malformed or a model input has a data type without a NumPy counterpart.
        """
        if not url.strip():
            raise ValueError("url must not be blank.")
        if not model_name.strip():
            raise ValueError("model_name must not be blank.")
        self._module: TritonClientModule = self.import_client(protocol)
        self._url: str = url
        self._clients: local = local()
        self._model_name: str = model_name
        self._model_version: str = model_version
        client: TritonClient = self._client()
        if not client.is_model_ready(model_name, model_version):
            raise RuntimeError(f"the model {model_name!r} is not ready on the Triton server at {url}.")
        options: dict[str, bool] = {"as_json": True} if protocol is TritonProtocol.GRPC else {}
        metadata: object = client.get_model_metadata(model_name, model_version, **options)
        self._input_types: dict[str, tuple[str, type[np.generic]]] = {}
        for name, datatype in self._tensors(metadata, "inputs"):
            element_type: type[np.generic] | None = self.DATATYPES.get(datatype)
            if element_type is None:
                raise TypeError(f"the model input {name!r} has the unsupported data type {datatype}.")
            self._input_types[name] = (datatype, element_type)
        self._output_names: tuple[str, ...] = tuple(name for name, _ in self._tensors(metadata, "outputs"))

    @staticmethod
    def import_client(protocol: TritonProtocol) -> TritonClientModule:
        """
        Import the ``tritonclient`` module of a protocol.

        Parameters
        ----------
        protocol : TritonProtocol
            Protocol to talk.

        Returns
        -------
        TritonClientModule
            ``tritonclient.http`` or ``tritonclient.grpc``.

        Raises
        ------
        ModuleNotFoundError
            If ``tritonclient`` or the dependencies of the protocol are not installed.
        """
        try:
            return cast(TritonClientModule, import_module(protocol.client_module))
        except ImportError as error:
            raise ModuleNotFoundError(
                f"Triton over {protocol.value} needs tritonclient[{protocol.value}]. "
                + "Install it with: uv pip install 'inference-engine[triton]' "
                + "--extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/",
                name=protocol.client_module,
            ) from error

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Inputs declared by the model.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """
        return tuple(self._input_types)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs declared by the model.

        Returns
        -------
        tuple[str, ...]
            Output names.
        """
        return self._output_names

    @property
    def model_name(self) -> str:
        """
        Model the server runs.

        Returns
        -------
        str
            Model name in the repository of the server.
        """
        return self._model_name

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        requests: list[TritonInferInput] = []
        for name, values in inputs.items():
            datatype, element_type = self._input_types[name]
            array: Array = self._converted(name, values, element_type)
            request: TritonInferInput = self._module.InferInput(name, list(array.shape), datatype)
            request.set_data_from_numpy(array)
            requests.append(request)
        result: TritonInferResult = self._client().infer(
            self._model_name,
            requests,
            model_version=self._model_version,
            outputs=[self._module.InferRequestedOutput(name) for name in self._output_names],
        )
        outputs: dict[str, Array] = {}
        for name in self._output_names:
            returned: Array | None = result.as_numpy(name)
            if returned is None:
                raise RuntimeError(f"the Triton server returned no {name!r} for the model {self._model_name!r}.")
            # tritonclient returns read-only views of the response.
            outputs[name] = np.require(returned, requirements="W")
        return outputs

    def _client(self) -> TritonClient:
        client: TritonClient | None = getattr(self._clients, "client", None)
        if client is None:
            client = self._module.InferenceServerClient(self._url)
            self._clients.client = client
        return client

    @staticmethod
    def _tensors(metadata: object, key: str) -> list[tuple[str, str]]:
        if not isinstance(metadata, Mapping):
            raise TypeError(f"the model metadata must be a JSON object. got {type(metadata).__name__}")
        tensors: object = cast(Mapping[str, object], metadata).get(key)
        if not isinstance(tensors, Sequence) or isinstance(tensors, str):
            raise TypeError(f"the model metadata lacks the list {key!r}.")
        described: list[tuple[str, str]] = []
        for tensor in cast(Sequence[object], tensors):
            fields: Mapping[str, object] = cast(Mapping[str, object], tensor) if isinstance(tensor, Mapping) else {}
            name: object = fields.get("name")
            datatype: object = fields.get("datatype")
            if not isinstance(name, str) or not isinstance(datatype, str):
                raise TypeError(f"every entry of {key!r} in the model metadata needs a name and a datatype.")
            described.append((name, datatype))
        return described
