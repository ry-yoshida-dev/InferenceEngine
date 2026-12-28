"""
Calls of a Triton Inference Server. ``model_runtime`` needs ``torch`` and is imported by its own name.
"""

from .protocol import TritonProtocol

__all__ = ["TritonProtocol"]
