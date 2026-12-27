import pytest
import torch

AVAILABLE_DEVICES: list[object] = [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")),
]
"""Every device type as test parameters, skipped where the machine lacks it."""
