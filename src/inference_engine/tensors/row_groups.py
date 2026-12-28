from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import torch
from array_utility import RowGroups

from ..options import Device
from .host_uploader import HostUploader


@dataclass(frozen=True, eq=False)
class TensorRowGroups:
    """
    How the rows of packed tensors are divided into consecutive groups, on their device.

    This is ``array_utility.RowGroups`` for a GPU pipeline, in the same terms: group ``g``, such as an image of a
    batch, owns the rows ``offsets[g]:offsets[g + 1]`` of every packed tensor. ``row_count`` is kept on the host, where
    the shape of any packed tensor tells it, so that the host waits for the device only where a method says so.

    Values are checked on the CPU only, since reading them elsewhere would make the host wait; malformed values on
    another device give undefined groups. ``to_row_groups`` checks them.

    Attributes
    ----------
    offsets : torch.Tensor
        ``int64`` first row of each group followed by the number of rows N, shape (G + 1,), non-decreasing from 0.
    row_count : int
        Number of rows N of every group together, which every packed tensor must have.

    Raises
    ------
    TypeError
        If ``offsets`` is not ``int64``.
    ValueError
        If ``offsets`` is not a non-empty vector, ``row_count`` is negative, or offsets on the CPU do not rise from 0
        to ``row_count`` without decreasing.
    """

    offsets: torch.Tensor
    row_count: int

    def __post_init__(self) -> None:
        if self.offsets.dtype != torch.int64:
            raise TypeError(f"offsets must be int64. got {self.offsets.dtype}")
        if self.offsets.ndim != 1 or self.offsets.shape[0] == 0:
            raise ValueError(f"offsets must be a non-empty vector. got shape {tuple(self.offsets.shape)}")
        if self.row_count < 0:
            raise ValueError(f"row_count must not be negative. got {self.row_count}")
        if self.offsets.device.type == Device.CPU and (
            int(self.offsets[0]) != 0
            or int(self.offsets[-1]) != self.row_count
            or bool((self.offsets.diff() < 0).any())
        ):
            raise ValueError(f"offsets must be non-decreasing from 0 to {self.row_count}. got {self.offsets.tolist()}")

    @classmethod
    def from_counts(cls, counts: torch.Tensor, row_count: int) -> TensorRowGroups:
        """
        Group rows by the number of rows of each group.

        Parameters
        ----------
        counts : torch.Tensor
            Integer number of rows of each group, shape (G,).
        row_count : int
            Sum of ``counts``, which reading from them would make the host wait.

        Returns
        -------
        TensorRowGroups
            G groups of ``row_count`` rows, on the device of ``counts``.

        Raises
        ------
        TypeError
            If ``counts`` does not hold integers.
        ValueError
            If ``counts`` is not a vector, or counts on the CPU are negative or do not sum to ``row_count``.
        """
        values: torch.Tensor = cls._integers(counts, "counts")
        return cls(torch.cat((values.new_zeros(1), values.cumsum(0))), row_count)

    @classmethod
    def from_group_indices(cls, group_indices: torch.Tensor, group_count: int) -> TensorRowGroups:
        """
        Group rows by the group of each row, such as the first column of ``is_valid.nonzero()`` for padded rows.

        Parameters
        ----------
        group_indices : torch.Tensor
            Non-decreasing integer group of each row, shape (N,).
        group_count : int
            Number of groups G, which the indices alone do not tell when the last groups are empty.

        Returns
        -------
        TensorRowGroups
            G groups of N rows, on the device of ``group_indices``.

        Raises
        ------
        TypeError
            If ``group_indices`` does not hold integers.
        ValueError
            If ``group_indices`` is not a vector, ``group_count`` is negative, or indices on the CPU decrease or leave
            ``[0, group_count)``.
        """
        if group_count < 0:
            raise ValueError(f"group_count must not be negative. got {group_count}")
        # A column of a wider tensor, as nonzero returns, is not contiguous, which searchsorted would copy each time.
        indices: torch.Tensor = cls._integers(group_indices, "group_indices").contiguous()
        if indices.device.type == Device.CPU and (
            bool((indices.diff() < 0).any()) or bool(((indices < 0) | (indices >= group_count)).any())
        ):
            raise ValueError(f"group_indices must be non-decreasing in [0, {group_count}).")
        bounds: torch.Tensor = torch.arange(group_count + 1, dtype=torch.int64, device=indices.device)
        groups: TensorRowGroups = cls(torch.searchsorted(indices, bounds), int(indices.shape[0]))
        # Fills the cached property, so the indices are not expanded from the offsets again.
        object.__setattr__(groups, "group_indices", indices)
        return groups

    @classmethod
    def from_row_groups(cls, groups: RowGroups, device: torch.device) -> TensorRowGroups:
        """
        Copy a grouping of the host to a device, without waiting for the device.

        Parameters
        ----------
        groups : RowGroups
            Grouping of NumPy arrays.
        device : torch.device
            Destination.

        Returns
        -------
        TensorRowGroups
            The same groups on ``device``.
        """
        return cls(HostUploader.tensor(groups.offsets, torch.int64, device), groups.row_count)

    @classmethod
    def concatenate(cls, parts: Sequence[TensorRowGroups]) -> TensorRowGroups:
        """
        Join the groups of several packed batches, in order, as ``torch.cat`` joins their tensors.

        Parameters
        ----------
        parts : Sequence[TensorRowGroups]
            Groupings on one device.

        Returns
        -------
        TensorRowGroups
            The only part itself, or the groups of every part.

        Raises
        ------
        ValueError
            If ``parts`` is empty.
        """
        if not parts:
            raise ValueError("parts must contain at least one grouping.")
        if len(parts) == 1:
            return parts[0]
        offsets: list[torch.Tensor] = [parts[0].offsets[:1]]
        row_count: int = 0
        for part in parts:
            offsets.append(part.offsets[1:] + row_count)
            row_count += part.row_count
        return cls(torch.cat(offsets), row_count)

    @property
    def device(self) -> torch.device:
        """
        Device the grouping is on.

        Returns
        -------
        torch.device
            Device of ``offsets``.
        """
        return self.offsets.device

    @property
    def group_count(self) -> int:
        """
        Number of groups, empty ones included.

        Returns
        -------
        int
            G.
        """
        return int(self.offsets.shape[0]) - 1

    @cached_property
    def counts(self) -> torch.Tensor:
        """
        Number of rows of each group, computed on the device once.

        Returns
        -------
        torch.Tensor
            ``int64`` counts, shape (G,).
        """
        with torch.inference_mode(False):
            return self.offsets.diff()

    @cached_property
    def group_indices(self) -> torch.Tensor:
        """
        Group of each row, computed on the device once.

        Returns
        -------
        torch.Tensor
            Non-decreasing ``int64`` indices in ``[0, G)``, shape (N,).
        """
        with torch.inference_mode(False):
            rows: torch.Tensor = torch.arange(self.row_count, dtype=torch.int64, device=self.device)
            return torch.searchsorted(self.offsets[1:], rows, right=True)

    def rows_of(self, group: int) -> slice:
        """
        Rows of one group. The host waits for the device: to visit every group, use ``to_row_groups`` once.

        Parameters
        ----------
        group : int
            Group in ``[0, G)``.

        Returns
        -------
        slice
            ``offsets[group]:offsets[group + 1]``.

        Raises
        ------
        IndexError
            If ``group`` is out of range.
        """
        if not 0 <= group < self.group_count:
            raise IndexError(f"group must be in [0, {self.group_count}). got {group}")
        start, stop = self.offsets[group : group + 2].cpu().unbind()
        return slice(int(start), int(stop))

    def select(self, rows: torch.Tensor) -> tuple[torch.Tensor, TensorRowGroups]:
        """
        Keep some rows; every group stays, possibly empty.

        Index every packed tensor with the returned rows: ``rows, groups = groups.select(scores > 0.5)``, then
        ``scores[rows]``. With a mask the host waits for the device once, for the number of rows kept.

        Parameters
        ----------
        rows : torch.Tensor
            Boolean mask of shape (N,), or integer rows in any order, which may repeat, on the device of the groups.

        Returns
        -------
        tuple[torch.Tensor, TensorRowGroups]
            The ``int64`` rows ordered by group, in the order given within a group, and the groups they form.

        Raises
        ------
        TypeError
            If ``rows`` holds neither booleans nor integers.
        ValueError
            If a mask does not have shape (N,), or the rows are not a vector.
        IndexError
            If a row on the CPU is outside ``[0, N)``.
        """
        if rows.dtype == torch.bool:
            if tuple(rows.shape) != (self.row_count,):
                raise ValueError(f"a mask must have shape ({self.row_count},). got {tuple(rows.shape)}")
            kept: torch.Tensor = rows.nonzero().squeeze(1)
            return kept, TensorRowGroups.from_group_indices(self.group_indices[kept], self.group_count)
        indices: torch.Tensor = self._positions(rows, self.row_count, "rows")
        group_indices: torch.Tensor = self.group_indices[indices]
        order: torch.Tensor = torch.argsort(group_indices, stable=True)
        return indices[order], TensorRowGroups.from_group_indices(group_indices[order], self.group_count)

    def select_groups(self, groups: torch.Tensor) -> tuple[torch.Tensor, TensorRowGroups]:
        """
        Keep some groups with all their rows, in the order given. The host waits for the device once, for the number
        of rows kept.

        Parameters
        ----------
        groups : torch.Tensor
            Integer groups in any order, which may repeat, shape (K,), on the device of the groups.

        Returns
        -------
        tuple[torch.Tensor, TensorRowGroups]
            The ``int64`` rows of the K groups, one group after another, and the K groups they form.

        Raises
        ------
        TypeError
            If ``groups`` does not hold integers.
        ValueError
            If ``groups`` is not a vector.
        IndexError
            If a group on the CPU is outside ``[0, G)``.
        """
        positions: torch.Tensor = self._positions(groups, self.group_count, "groups")
        counts: torch.Tensor = self.counts[positions]
        selected: TensorRowGroups = TensorRowGroups.from_counts(counts, int(counts.sum()))
        # A selected row is the first row of its source group plus its place within the group.
        shifts: torch.Tensor = self.offsets[positions] - selected.offsets[:-1]
        places: torch.Tensor = torch.arange(selected.row_count, dtype=torch.int64, device=self.device)
        return shifts[selected.group_indices] + places, selected

    def to(self, device: torch.device) -> TensorRowGroups:
        """
        Move the grouping to another device; only a move to the CPU makes the host wait.

        Parameters
        ----------
        device : torch.device
            Destination.

        Returns
        -------
        TensorRowGroups
            This grouping when it is already there, else a copy.
        """
        offsets: torch.Tensor = HostUploader.move(self.offsets, device)
        return self if offsets is self.offsets else TensorRowGroups(offsets, self.row_count)

    def to_row_groups(self) -> RowGroups:
        """
        Copy the grouping to the host, waiting for the device, and check its values.

        Returns
        -------
        RowGroups
            The same groups for NumPy arrays.

        Raises
        ------
        ValueError
            If the offsets do not rise from 0 to ``row_count`` without decreasing.
        """
        groups: RowGroups = RowGroups(self.offsets.to(Device.CPU, copy=True).numpy())
        if groups.row_count != self.row_count:
            raise ValueError(f"offsets must end at {self.row_count}. got {groups.row_count}")
        return groups

    @classmethod
    def _positions(cls, values: torch.Tensor, length: int, name: str) -> torch.Tensor:
        positions: torch.Tensor = cls._integers(values, name)
        if positions.device.type == Device.CPU and bool(((positions < 0) | (positions >= length)).any()):
            raise IndexError(f"{name} must be in [0, {length}). got {positions.tolist()}")
        return positions

    @staticmethod
    def _integers(values: torch.Tensor, name: str) -> torch.Tensor:
        if values.is_floating_point() or values.is_complex() or values.dtype == torch.bool:
            raise TypeError(f"{name} must hold integers. got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"{name} must be a vector. got shape {tuple(values.shape)}")
        return values.to(torch.int64)
