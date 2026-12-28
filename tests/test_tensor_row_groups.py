import numpy as np
import pytest
import torch
from array_utility import RowGroups
from devices import AVAILABLE_DEVICES

from inference_engine import TensorRowGroups


@pytest.fixture(params=AVAILABLE_DEVICES)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(str(request.param))


def integers(values: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device=device)


@pytest.mark.parametrize("counts", [[2, 0, 3], [0, 2, 0], [0, 0], [], [4]])
def test_every_construction_matches_the_numpy_grouping(counts: list[int], device: torch.device) -> None:
    expected: RowGroups = RowGroups.from_counts(np.array(counts, dtype=np.int64))
    for groups in (
        TensorRowGroups(integers(expected.offsets.tolist(), device), expected.row_count),
        TensorRowGroups.from_counts(integers(counts, device), expected.row_count),
        TensorRowGroups.from_group_indices(integers(expected.group_indices.tolist(), device), expected.group_count),
        TensorRowGroups.from_row_groups(expected, device),
    ):
        assert groups.device.type == device.type
        assert (groups.group_count, groups.row_count) == (expected.group_count, expected.row_count)
        assert groups.offsets.tolist() == expected.offsets.tolist()
        assert groups.counts.tolist() == counts
        assert groups.group_indices.tolist() == expected.group_indices.tolist()
        assert groups.group_indices.dtype == torch.int64
        assert groups.to_row_groups().offsets.tolist() == expected.offsets.tolist()
        assert [groups.rows_of(group) for group in range(groups.group_count)] == [
            expected.rows_of(group) for group in range(expected.group_count)
        ]


def test_selections_match_the_numpy_grouping(device: torch.device) -> None:
    generator: np.random.Generator = np.random.default_rng(0)
    for _ in range(20):
        expected: RowGroups = RowGroups.from_counts(generator.integers(0, 5, size=6))
        groups: TensorRowGroups = TensorRowGroups.from_row_groups(expected, device)
        mask: np.ndarray = generator.random(expected.row_count) > 0.5
        rows: np.ndarray = generator.permutation(expected.row_count)[: expected.row_count // 2]
        chosen: np.ndarray = generator.integers(0, 6, size=4)
        for (numpy_rows, numpy_groups), (tensor_rows, tensor_groups) in (
            (expected.select(mask), groups.select(torch.tensor(mask, device=device))),
            (expected.select(rows), groups.select(torch.tensor(rows, device=device))),
            (expected.select_groups(chosen), groups.select_groups(torch.tensor(chosen, device=device))),
        ):
            assert tensor_rows.tolist() == numpy_rows.tolist()
            assert tensor_groups.offsets.tolist() == numpy_groups.offsets.tolist()
            assert tensor_groups.row_count == numpy_groups.row_count


def test_padded_rows_are_packed(device: torch.device) -> None:
    is_valid: torch.Tensor = torch.tensor([[True, False, True], [False] * 3, [True, True, False]], device=device)
    image_indices, columns = is_valid.nonzero(as_tuple=True)
    groups: TensorRowGroups = TensorRowGroups.from_group_indices(image_indices, 3)
    assert groups.offsets.tolist() == [0, 2, 2, 4]
    assert columns.tolist() == [0, 2, 0, 1]


def test_concatenate_joins_the_groups(device: torch.device) -> None:
    first: TensorRowGroups = TensorRowGroups.from_counts(integers([1, 2], device), 3)
    second: TensorRowGroups = TensorRowGroups.from_counts(integers([0, 1], device), 1)
    assert TensorRowGroups.concatenate([first]) is first
    joined: TensorRowGroups = TensorRowGroups.concatenate([first, second])
    assert (joined.offsets.tolist(), joined.row_count) == ([0, 1, 3, 3, 4], 4)
    with pytest.raises(ValueError, match="at least one"):
        TensorRowGroups.concatenate([])


def test_to_moves_only_when_needed(device: torch.device) -> None:
    groups: TensorRowGroups = TensorRowGroups(torch.tensor([0, 2, 3]), 3)
    moved: TensorRowGroups = groups.to(device)
    assert moved.device.type == device.type
    assert moved.to(moved.device) is moved
    assert groups.to(torch.device("cpu")) is groups


def test_indices_first_used_in_inference_mode_serve_training(device: torch.device) -> None:
    groups: TensorRowGroups = TensorRowGroups(integers([0, 1, 3], device), 3)
    with torch.inference_mode():
        assert groups.group_indices.tolist() == [0, 1, 1]
    values: torch.Tensor = torch.ones(2, device=device, requires_grad=True)
    torch.autograd.backward(values[groups.group_indices].sum())
    assert values.grad is not None
    assert values.grad.tolist() == [1.0, 2.0]


def test_groups_made_in_inference_mode_are_usable_outside(device: torch.device) -> None:
    with torch.inference_mode():
        groups: TensorRowGroups = TensorRowGroups.from_counts(integers([1, 2], device), 3)
    assert groups.counts.tolist() == [1, 2]
    assert groups.group_indices.tolist() == [0, 1, 1]


@pytest.mark.parametrize(("offsets", "row_count"), [([], 0), ([1, 2], 2), ([0, 3, 2], 2), ([0, 2], 3), ([0], -1)])
def test_malformed_offsets_on_the_cpu_are_refused(offsets: list[int], row_count: int) -> None:
    with pytest.raises(ValueError, match="must"):
        TensorRowGroups(torch.tensor(offsets, dtype=torch.int64), row_count)


def test_malformed_values_on_the_cpu_are_refused() -> None:
    groups: TensorRowGroups = TensorRowGroups(torch.tensor([0, 2, 3]), 3)
    with pytest.raises(TypeError, match="offsets must be int64"):
        TensorRowGroups(torch.tensor([0, 1], dtype=torch.int32), 1)
    with pytest.raises(TypeError, match="counts must hold integers"):
        TensorRowGroups.from_counts(torch.tensor([1.0]), 1)
    with pytest.raises(TypeError, match="rows must hold integers"):
        groups.select(torch.tensor([1.0]))
    for indices in ([1, 0], [0, 2], [-1, 0]):
        with pytest.raises(ValueError, match="non-decreasing in"):
            TensorRowGroups.from_group_indices(torch.tensor(indices), 2)
    with pytest.raises(ValueError, match="mask"):
        groups.select(torch.tensor([True]))
    with pytest.raises(IndexError, match=r"rows must be in \[0, 3\)"):
        groups.select(torch.tensor([3]))
    with pytest.raises(IndexError, match=r"groups must be in \[0, 2\)"):
        groups.select_groups(torch.tensor([-1]))
    with pytest.raises(IndexError, match=r"group must be in \[0, 2\)"):
        groups.rows_of(2)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_malformed_values_of_a_device_are_found_on_the_host() -> None:
    device: torch.device = torch.device("mps")
    with pytest.raises(ValueError, match="must end at 3"):
        TensorRowGroups(integers([0, 2], device), 3).to_row_groups()
    with pytest.raises(ValueError, match="non-decreasing"):
        TensorRowGroups(integers([0, 3, 2], device), 2).to_row_groups()


def test_groups_on_the_host_do_not_follow_later_changes_of_the_tensor() -> None:
    offsets: torch.Tensor = torch.tensor([0, 2, 3])
    groups: RowGroups = TensorRowGroups(offsets, 3).to_row_groups()
    offsets[1] = 1
    assert groups.offsets.tolist() == [0, 2, 3]
