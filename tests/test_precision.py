import pytest

from inference_engine import Precision


@pytest.mark.parametrize(
    ("precision", "is_cpu_supported"),
    [(Precision.FLOAT32, True), (Precision.FLOAT16, False), (Precision.BFLOAT16, True)],
)
def test_cpu_support(precision: Precision, is_cpu_supported: bool) -> None:
    assert precision.is_cpu_supported is is_cpu_supported


def test_parses_by_value() -> None:
    assert Precision("bfloat16") is Precision.BFLOAT16
