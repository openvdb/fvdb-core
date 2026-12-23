# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import itertools
import unittest
from dataclasses import dataclass

import numpy as np
import torch

from fvdb import Grid, GridBatch, JaggedTensor

from . import expand_tests


@dataclass(frozen=True)
class GridAdapter:
    """Adapt one tensor per grid to the input format of each grid API."""

    grid_type: type[Grid] | type[GridBatch]
    grid_count: int

    def __str__(self):
        return f"{self.grid_type.__name__}_{self.grid_count}"

    def pack(self, parts: list[torch.Tensor]) -> torch.Tensor | JaggedTensor:
        if len(parts) != self.grid_count:
            raise ValueError(f"Expected {self.grid_count} tensors, got {len(parts)}")
        if self.grid_type is Grid:
            (part,) = parts
            return part
        return JaggedTensor(parts)

    def from_points(self, parts: list[torch.Tensor], voxel_size: float) -> Grid | GridBatch:
        points = self.pack(parts)
        if isinstance(points, torch.Tensor):
            return Grid.from_points(points, voxel_size=voxel_size)
        return GridBatch.from_points(points, voxel_sizes=voxel_size)

    def from_ijk_like(self, grid: Grid | GridBatch, parts: list[torch.Tensor]) -> Grid | GridBatch:
        """Build a grid from per-grid coordinates using the input grid's spatial transforms."""
        ijk = self.pack(parts)
        if isinstance(grid, Grid) and isinstance(ijk, torch.Tensor):
            return Grid.from_ijk(ijk, voxel_size=grid.voxel_size, origin=grid.origin)
        if isinstance(grid, GridBatch) and isinstance(ijk, JaggedTensor):
            return GridBatch.from_ijk(ijk, voxel_sizes=grid.voxel_sizes, origins=grid.origins)
        raise TypeError(f"Expected {self.grid_type.__name__}, got {type(grid).__name__}")


def _grid_cases(*batch_sizes: int):
    adapters = [GridAdapter(Grid, 1)] + [GridAdapter(GridBatch, n) for n in batch_sizes]
    return list(itertools.product(["cpu", "cuda"], adapters))


GRID_CASES = _grid_cases(2)


def _random_points(grid_count: int, device: torch.device | str) -> list[torch.Tensor]:
    counts = torch.randint(0, 1000, (grid_count,), device=device).tolist()
    return [torch.randn((n, 3), dtype=torch.float32, device=device) for n in counts]


def _ijk_per_grid(grid: Grid | GridBatch):
    # Put data into uniform array of tensors or jagged tensors for assertion
    return [grid.ijk] if isinstance(grid, Grid) else grid.ijk.unbind()


class TestBasicOpsCommon(unittest.TestCase):
    def setUp(self):
        torch.random.manual_seed(0)
        np.random.seed(0)

    def assertGridIJKEqual(self, actual, expected):
        self.assertIsInstance(actual, type(expected))
        torch.testing.assert_close(_ijk_per_grid(actual), _ijk_per_grid(expected), rtol=0, atol=0)

    @expand_tests(GRID_CASES)
    def test_dilate_grid(self, device, case: GridAdapter):
        grid = case.from_points(_random_points(case.grid_count, device), voxel_size=0.4)
        radius = 2

        # Expand each voxel by the full cube of offsets. from_ijk removes overlaps within each grid.
        axis = torch.arange(-radius, radius + 1, dtype=torch.int32, device=device)
        offsets = torch.cartesian_prod(axis, axis, axis)
        expected_ijk = [(ijk[:, None, :] + offsets).reshape(-1, 3) for ijk in _ijk_per_grid(grid)]
        expected = case.from_ijk_like(grid, expected_ijk)

        self.assertGridIJKEqual(grid.dilated_grid(radius), expected)

    @expand_tests(_grid_cases(1, 2))
    def test_dilate_grid_zero(self, device, case: GridAdapter):
        points = [torch.randn(500, 3, device=device, dtype=torch.float32) for _ in range(case.grid_count)]
        grid = case.from_points(points, voxel_size=0.3)

        # GridBatch can return itself for zero dilation, so preserve the original coordinates first.
        expected = case.from_ijk_like(grid, _ijk_per_grid(grid))
        self.assertGridIJKEqual(grid.dilated_grid(0), expected)

    @expand_tests(GRID_CASES)
    def test_merge_grids(self, device, case: GridAdapter):
        grid1 = case.from_points(_random_points(case.grid_count, device), voxel_size=0.4)
        grid2 = case.from_points(_random_points(case.grid_count, device), voxel_size=0.4)

        # Concatenate each pair separately. from_ijk removes duplicate coordinates.
        pairs = zip(_ijk_per_grid(grid1), _ijk_per_grid(grid2), strict=True)
        expected = case.from_ijk_like(grid1, [torch.cat(pair) for pair in pairs])

        self.assertGridIJKEqual(grid1.merged_grid(grid2), expected)
        self.assertGridIJKEqual(grid2.merged_grid(grid1), expected)
        self.assertGridIJKEqual(grid1.merged_grid(grid1), grid1)

    @expand_tests(GRID_CASES)
    def test_merge_empty_grids(self, device, case: GridAdapter):
        # Prepare the data objects which can be either Grid or GridBatch
        points = _random_points(case.grid_count, device)
        grid = case.from_points(points, voxel_size=0.4)
        empty = case.from_points([p[:0] for p in points], voxel_size=0.4)

        # Common logic for both Grid and Grid Batch: it test the merge both way.
        self.assertGridIJKEqual(grid.merged_grid(empty), grid)
        self.assertGridIJKEqual(empty.merged_grid(grid), grid)
        self.assertGridIJKEqual(empty.merged_grid(empty), empty)
