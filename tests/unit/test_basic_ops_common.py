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


GRID_CASES = list(itertools.product(["cpu", "cuda"], [GridAdapter(Grid, 1), GridAdapter(GridBatch, 2)]))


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
    def test_merge_empty_grids(self, device, case: GridAdapter):
        # Prepare the data objects which can be either Grid or GridBatch
        counts = torch.randint(0, 1000, (case.grid_count,), device=device).tolist()
        points = [torch.randn((n, 3), dtype=torch.float32, device=device) for n in counts]
        grid = case.from_points(points, voxel_size=0.4)
        empty = case.from_points([p[:0] for p in points], voxel_size=0.4)

        # Common logic for both Grid and Grid Batch: it test the merge both way.
        self.assertGridIJKEqual(grid.merged_grid(empty), grid)
        self.assertGridIJKEqual(empty.merged_grid(grid), grid)
        self.assertGridIJKEqual(empty.merged_grid(empty), empty)
