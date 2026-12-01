# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Equivalence tests for ops whose CUDA path iterates active voxels through the cached
VoxelBlockManager (issue #817): coarsened_grid with factors that are not powers of two (the
coordinate path, coarseIJKForFineGrid), the clip in-bounds mask (activeVoxelsInBoundsMask) and
edge_network (gridEdgeNetwork).

Each op is pinned against an independently computed expected result and against the CPU
implementation, which still walks leaves, on batches with empty members, coordinates straddling
root-tile boundaries, members of unequal sizes, and sliced views (whose VBMs are slices of the
parent batch's).
"""

import unittest

import torch
from parameterized import parameterized

import fvdb
from fvdb import GridBatch, JaggedTensor, _fvdb_cpp

_BATCH_NAMES = ("mixed_sizes", "empty_members", "tile_boundaries", "single_grid", "larger_batch")


def _batches():
    torch.manual_seed(7)
    return {
        "mixed_sizes": [
            torch.randint(-8, 8, (200, 3), dtype=torch.int32),
            torch.tensor([[0, 0, 0]], dtype=torch.int32),
            torch.randint(20, 60, (500, 3), dtype=torch.int32),
        ],
        "empty_members": [
            torch.empty((0, 3), dtype=torch.int32),
            torch.randint(-10, 10, (100, 3), dtype=torch.int32),
            torch.empty((0, 3), dtype=torch.int32),
            torch.tensor([[5, 5, 5], [5, 5, 6]], dtype=torch.int32),
            torch.empty((0, 3), dtype=torch.int32),
        ],
        "tile_boundaries": [
            torch.tensor(
                [
                    [-4097, -4097, -4097],
                    [-4096, -4096, -4096],
                    [-2049, 0, 0],
                    [-1, -1, -1],
                    [0, 0, 0],
                    [4095, 4095, 4095],
                    [4096, 4096, 4096],
                    [4096, -4097, 0],
                ],
                dtype=torch.int32,
            ),
            torch.randint(-4200, -3900, (300, 3), dtype=torch.int32),
            torch.randint(3900, 4200, (300, 3), dtype=torch.int32),
        ],
        # Several leaves, some partly and some fully occupied.
        "single_grid": [
            torch.cat(
                [
                    torch.randint(-40, 40, (3000, 3), dtype=torch.int32),
                    torch.stack(
                        torch.meshgrid(torch.arange(8), torch.arange(8), torch.arange(8), indexing="ij"), dim=-1
                    )
                    .reshape(-1, 3)
                    .to(torch.int32),
                ]
            ),
        ],
        "larger_batch": [torch.randint(-32, 32, (50 + 37 * i, 3), dtype=torch.int32) for i in range(16)],
    }


def _build(ijks, device, voxel_size=1.0, origin=0.0):
    jt = JaggedTensor([t.to(device=device, dtype=torch.int32) for t in ijks])
    return GridBatch.from_ijk(jt, voxel_sizes=voxel_size, origins=origin)


def _members(grid: GridBatch):
    """Each member's ijk (int32, on grid.device) in the grid's canonical voxel order."""
    return [grid.ijk.jdata[grid.ijk.joffsets[b] : grid.ijk.joffsets[b + 1]] for b in range(grid.grid_count)]


def _expected_coarsen_ijk(ijk: torch.Tensor, factor) -> torch.Tensor:
    if ijk.numel() == 0:
        return ijk.reshape(0, 3)
    f = torch.tensor(factor, dtype=torch.int64, device=ijk.device).expand(3)
    return torch.unique(torch.div(ijk.to(torch.int64), f, rounding_mode="floor"), dim=0).to(torch.int32)


def _expected_edge_vertices(ijk: torch.Tensor) -> torch.Tensor:
    # Corner idx -> (ix, iy, iz) = (idx >> 2 & 1, idx >> 1 & 1, idx & 1), at ijk + corner - 0.5.
    idx = torch.arange(8, device=ijk.device)
    corners = torch.stack([(idx >> 2) & 1, (idx >> 1) & 1, idx & 1], dim=-1)
    return ((ijk[:, None, :].to(torch.int64) + corners[None]).to(torch.float32) - 0.5).reshape(-1, 3)


def _expected_edges(num_voxels: int, device) -> torch.Tensor:
    local = torch.tensor(
        [[0, 1], [0, 2], [0, 4], [2, 3], [2, 6], [3, 7], [3, 1], [7, 6], [6, 4], [7, 5], [5, 4], [1, 5]],
        dtype=torch.int64,
        device=device,
    )
    base = torch.arange(num_voxels, dtype=torch.int64, device=device)[:, None, None] * 8
    return (base + local[None]).reshape(-1, 2)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestVbmIterationOps(unittest.TestCase):
    # ---------------------------------------------------------------- coarseIJKForFineGrid
    @parameterized.expand([(name, factor) for name in _BATCH_NAMES for factor in (3, 5, (2, 3, 1))])
    def test_coarsened_grid_non_power_of_two(self, name, factor):
        coords = _batches()[name]
        grid = _build(coords, "cuda")
        for attempt in ("cold", "warm"):
            result = grid.coarsened_grid(factor)
            expected = _build([_expected_coarsen_ijk(c, factor) for c in coords], "cuda")
            msg = f"{name} coarsen x{factor} ({attempt} VBM)"
            self.assertTrue(torch.equal(result.num_voxels, expected.num_voxels), msg)
            self.assertTrue(torch.equal(result.ijk.jdata, expected.ijk.jdata), msg)
        cpu = _build(coords, "cpu").coarsened_grid(factor)
        self.assertTrue(torch.equal(result.ijk.jdata.cpu(), cpu.ijk.jdata), f"{name} coarsen x{factor} vs CPU")

    def test_coarsened_grid_non_power_of_two_sliced_view(self):
        coords = _batches()["mixed_sizes"]
        view = _build(coords, "cuda")[1:]
        result = view.coarsened_grid(3)
        standalone = _build(coords[1:], "cuda").coarsened_grid(3)
        self.assertTrue(torch.equal(result.ijk.jdata, standalone.ijk.jdata))
        self.assertTrue(torch.equal(result.ijk.joffsets, standalone.ijk.joffsets))

    # ---------------------------------------------------------------- activeVoxelsInBoundsMask
    def _check_clip_mask(self, grid: GridBatch, bmin, bmax, msg: str):
        clipped, mask = _fvdb_cpp.clip_grid_with_mask(grid.data, bmin, bmax)
        mask = JaggedTensor(impl=mask)
        expected = []
        for b, ijk in enumerate(_members(grid)):
            lo = torch.tensor(bmin[b], dtype=torch.int32, device=ijk.device)
            hi = torch.tensor(bmax[b], dtype=torch.int32, device=ijk.device)
            expected.append(torch.all((ijk >= lo) & (ijk <= hi), dim=-1))
        self.assertTrue(torch.equal(mask.jdata, torch.cat(expected)), msg)
        self.assertTrue(torch.equal(mask.joffsets, grid.ijk.joffsets), msg)
        return mask

    @parameterized.expand([(name,) for name in _BATCH_NAMES])
    def test_clip_in_bounds_mask(self, name):
        coords = _batches()[name]
        n = len(coords)
        # Per-member boxes: one cutting through the data, one covering a single voxel corner, and
        # one missing every voxel, cycled over the members.
        boxes = [([-3, -2, -5], [6, 4, 2]), ([0, 0, 0], [0, 0, 0]), ([10000, 10000, 10000], [10001, 10001, 10001])]
        bmin = [list(boxes[b % 3][0]) for b in range(n)]
        bmax = [list(boxes[b % 3][1]) for b in range(n)]
        if name == "tile_boundaries":
            bmin, bmax = [[-4100, -4100, -4100]] * n, [[0, 4095, 4095]] * n
        grid = _build(coords, "cuda")
        for attempt in ("cold", "warm"):
            mask = self._check_clip_mask(grid, bmin, bmax, f"{name} ({attempt} VBM)")
        cpu_grid = _build(coords, "cpu")
        _, cpu_mask = _fvdb_cpp.clip_grid_with_mask(cpu_grid.data, bmin, bmax)
        self.assertTrue(torch.equal(mask.jdata.cpu(), JaggedTensor(impl=cpu_mask).jdata), f"{name} vs CPU")

    def test_clip_rejects_wrong_bbox_count(self):
        grid = _build(_batches()["mixed_sizes"], "cuda")
        for count in (grid.grid_count - 1, grid.grid_count + 1):
            with self.assertRaises(ValueError):
                _fvdb_cpp.clip_grid_with_mask(grid.data, [[0, 0, 0]] * count, [[1, 1, 1]] * count)
        with self.assertRaises(ValueError):
            _fvdb_cpp.clip_grid_with_mask(grid.data, [[0, 0, 0]] * grid.grid_count, [[1, 1, 1]])

    def test_clip_in_bounds_mask_sliced_view(self):
        coords = _batches()["larger_batch"]
        view = _build(coords, "cuda")[3:11]
        bmin, bmax = [[-5, -20, 0]] * view.grid_count, [[12, 3, 30]] * view.grid_count
        mask = self._check_clip_mask(view, bmin, bmax, "sliced view")
        standalone = _build(coords[3:11], "cuda")
        _, standalone_mask = _fvdb_cpp.clip_grid_with_mask(standalone.data, bmin, bmax)
        self.assertTrue(torch.equal(mask.jdata, JaggedTensor(impl=standalone_mask).jdata))

    # ---------------------------------------------------------------- gridEdgeNetwork
    @parameterized.expand([(name,) for name in _BATCH_NAMES])
    def test_edge_network(self, name):
        coords = _batches()[name]
        grid = _build(coords, "cuda", voxel_size=[0.5, 0.25, 2.0], origin=[1.0, -3.0, 0.5])
        cpu_grid = _build(coords, "cpu", voxel_size=[0.5, 0.25, 2.0], origin=[1.0, -3.0, 0.5])
        # Expected values come from the CPU grid (same canonical voxel order): reading the CUDA
        # grid's ijk here would build its VBMs and make the first edge_network call warm.
        members = [m.to(grid.device) for m in _members(cpu_grid)]
        for attempt in ("cold", "warm"):
            verts, edges = fvdb.functional.edge_network_batch(grid, return_voxel_coordinates=True)
            msg = f"{name} ({attempt} VBM)"
            self.assertTrue(torch.equal(verts.jdata, torch.cat([_expected_edge_vertices(m) for m in members])), msg)
            self.assertTrue(
                torch.equal(edges.jdata, torch.cat([_expected_edges(len(m), grid.device) for m in members])), msg
            )
            if grid.grid_count > 1:
                counts = torch.tensor([len(m) for m in members], device=grid.device)
                bidx = torch.repeat_interleave(torch.arange(grid.grid_count, device=grid.device), counts)
                self.assertTrue(torch.equal(verts.jidx.to(torch.int64), bidx.repeat_interleave(8)), msg)
                self.assertTrue(torch.equal(edges.jidx.to(torch.int64), bidx.repeat_interleave(12)), msg)
        for voxel_coords in (True, False):
            verts, edges = fvdb.functional.edge_network_batch(grid, return_voxel_coordinates=voxel_coords)
            cpu_verts, cpu_edges = fvdb.functional.edge_network_batch(cpu_grid, return_voxel_coordinates=voxel_coords)
            msg = f"{name} vs CPU (voxel_coords={voxel_coords})"
            torch.testing.assert_close(verts.jdata.cpu(), cpu_verts.jdata, rtol=0, atol=1e-4, msg=msg)
            self.assertTrue(torch.equal(edges.jdata.cpu(), cpu_edges.jdata), msg)
            self.assertTrue(torch.equal(verts.jidx.cpu(), cpu_verts.jidx), msg)

    def test_edge_network_sliced_view(self):
        coords = _batches()["mixed_sizes"]
        view = _build(coords, "cuda")[1:]
        standalone = _build(coords[1:], "cuda")
        for voxel_coords in (True, False):
            verts, edges = fvdb.functional.edge_network_batch(view, return_voxel_coordinates=voxel_coords)
            s_verts, s_edges = fvdb.functional.edge_network_batch(standalone, return_voxel_coordinates=voxel_coords)
            self.assertTrue(torch.equal(verts.jdata, s_verts.jdata))
            self.assertTrue(torch.equal(edges.jdata, s_edges.jdata))
            self.assertTrue(torch.equal(verts.jidx, s_verts.jidx))


if __name__ == "__main__":
    unittest.main()
