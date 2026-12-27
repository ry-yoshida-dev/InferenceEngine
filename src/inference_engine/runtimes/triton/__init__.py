"""
Triton Inference Server: options and the model repository. ``model_runtime`` needs ``torch`` and is imported by
its own name.
"""

from .instance_kind import TritonInstanceKind
from .model_config import TritonModelConfig
from .model_repository import TritonModelRepository
from .protocol import TritonProtocol

__all__ = [
    "TritonInstanceKind",
    "TritonModelConfig",
    "TritonModelRepository",
    "TritonProtocol",
]
