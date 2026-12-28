import subprocess
import sys

import pytest

import inference_engine

REPORT_HEAVY_MODULES: str = """
import sys
loaded = {"torch", "onnxruntime", "tritonclient"} & set(sys.modules)
assert not loaded, sorted(loaded)
"""


def run_in_a_new_interpreter(code: str) -> None:
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "code",
    [
        "import inference_engine",
        "from inference_engine import Device, OnnxRuntimeOptions, Precision, RuntimeKind, TritonModelConfig",
        "import inference_engine.options, inference_engine.runtimes.onnx.options, inference_engine.runtimes.triton",
        "import inference_engine.export, inference_engine.export.onnx",
        """
from dataclass_initializer import DataclassInitializer
from omegaconf import OmegaConf
from inference_engine import OnnxAccelerator, RuntimeSettings
section = OmegaConf.create("{device: cuda, runtime: onnx, onnx_runtime: {accelerator: tensorrt}}")
settings = DataclassInitializer.build(RuntimeSettings, section)
assert settings.onnx_runtime.accelerator is OnnxAccelerator.TENSORRT
""",
    ],
)
def test_options_and_settings_load_no_framework(code: str) -> None:
    run_in_a_new_interpreter(code + REPORT_HEAVY_MODULES)


def test_a_runtime_is_imported_from_the_package_on_first_access() -> None:
    run_in_a_new_interpreter(
        "import sys\nfrom inference_engine import TorchDevicePlacement\n"
        + "assert TorchDevicePlacement.__module__ == 'inference_engine.runtimes.pytorch.device_placement'\n"
        + "assert 'torch' in sys.modules"
    )


def test_every_public_name_resolves() -> None:
    for name in inference_engine.__all__:
        assert getattr(inference_engine, name) is not None
    with pytest.raises(AttributeError, match="no attribute 'Missing'"):
        getattr(inference_engine, "Missing")  # noqa: B009
