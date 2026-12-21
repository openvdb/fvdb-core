# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Gradients of marching-cubes vertices with respect to the scalar field."""

import unittest
from unittest import mock

import torch

import fvdb
from fvdb import _fvdb_cpp
from fvdb.functional._meshing import _MC_SNAP_EPS

_DEVICES = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]


def _sphere_field(grid: fvdb.GridBatch, centre: float, radius: float) -> torch.Tensor:
    """Signed distance to a sphere at each voxel centre, pushed away from zero.

    The offset keeps every value well clear of the kernel's snap threshold (``_MC_SNAP_EPS``) and of sign flips under
    finite differences, so the mesh topology is fixed around the evaluation point.
    """
    xyz = grid.voxel_to_world(grid.ijk.float()).jdata.double()
    phi = (xyz - centre).norm(dim=-1) - radius
    return phi + 0.05 * radius * torch.where(phi < 0, -1.0, 1.0).to(phi)


def _reference_vertices(grid: fvdb.GridBatch, field: torch.Tensor, keys: torch.Tensor, level: float) -> torch.Tensor:
    """Differentiable torch reconstruction of the kernel's vertices from their edge keys."""
    xyz = grid.voxel_to_world(grid.ijk.to(field.dtype)).jdata.to(field.dtype)
    flat = field.reshape(-1)
    a, b = keys[:, 1], keys[:, 2]
    f_a = flat[a] - level
    f_b = flat[b] - level
    t = (f_a / (f_a - f_b))[:, None]
    return xyz[a] + t * (xyz[b] - xyz[a])


class MarchingCubesGradTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _batch(self, device: str) -> fvdb.GridBatch:
        # Same topology, different voxel sizes and origins per grid.
        return fvdb.GridBatch.from_dense(
            2,
            [10, 10, 10],
            voxel_sizes=[[0.1, 0.1, 0.1], [0.2, 0.15, 0.1]],
            origins=[[0.0, 0.0, 0.0], [0.3, -0.2, 0.1]],
            device=device,
        )

    def _batch_field(self, grid: fvdb.GridBatch) -> torch.Tensor:
        fields = []
        for i, radius in enumerate([0.3, 0.55]):
            gi = grid[i]
            centre = gi.voxel_to_world(fvdb.JaggedTensor([torch.full((1, 3), 4.5, device=grid.device)])).jdata
            fields.append(_sphere_field(gi, centre, radius))
        return torch.cat(fields)

    def test_vertices_match_edge_key_reconstruction(self):
        for device in _DEVICES:
            with self.subTest(device=device):
                grid = self._batch(device)
                field = self._batch_field(grid)
                level = 0.01
                v, _, keys = grid.marching_cubes(grid.jagged_like(field), level)
                self.assertGreater(v.jdata.shape[0], 0)
                expected = _reference_vertices(grid, field, keys.jdata, level)
                self.assertLess((v.jdata - expected).abs().max().item(), 1e-6)

    def test_gradient_matches_reference(self):
        for device in _DEVICES:
            for shape in ("flat", "column"):
                with self.subTest(device=device, shape=shape):
                    grid = self._batch(device)
                    field = self._batch_field(grid)
                    if shape == "column":
                        field = field[:, None]
                    level = 0.01
                    x = field.clone().requires_grad_(True)
                    v, _, keys = grid.marching_cubes(grid.jagged_like(x), level)
                    self.assertTrue(v.jdata.requires_grad)
                    upstream = torch.randn_like(v.jdata)
                    (grad,) = torch.autograd.grad(v.jdata, x, upstream)
                    self.assertEqual(grad.shape, field.shape)

                    x_ref = field.clone().requires_grad_(True)
                    ref = _reference_vertices(grid, x_ref, keys.jdata, level)
                    (expected,) = torch.autograd.grad(ref, x_ref, upstream)
                    self.assertLess((grad - expected).abs().max().item(), 1e-9)
                    self.assertGreater(expected.abs().max().item(), 0.0)

    def test_gradcheck(self):
        for device in _DEVICES:
            with self.subTest(device=device):
                grid = fvdb.Grid.from_dense([6, 6, 6], voxel_size=0.1, origin=[0.05, 0.0, -0.1], device=device)
                gb = fvdb.GridBatch.from_dense(1, [6, 6, 6], voxel_sizes=0.1, origins=[0.05, 0.0, -0.1], device=device)
                centre = gb.voxel_to_world(fvdb.JaggedTensor([torch.full((1, 3), 2.5, device=device)])).jdata
                field = _sphere_field(gb, centre, 0.17).requires_grad_(True)

                def fn(t):
                    return grid.marching_cubes(t, 0.0)[0]

                self.assertGreater(fn(field).shape[0], 0)
                self.assertTrue(torch.autograd.gradcheck(fn, (field,)))
                self.assertTrue(torch.autograd.gradgradcheck(fn, (field,)))

    def test_double_backward_finite_with_snapped_vertices(self):
        grid = fvdb.Grid.from_dense([4, 4, 4], voxel_size=0.1, device=_DEVICES[0])
        ijk = grid.ijk
        field = torch.where(ijk[:, 0] < 2, -1.0, 1.0).double()
        # A snapped sign-change pair whose denominator squared underflows to zero: dividing by it on the
        # unselected torch.where branch would make the double backward NaN.
        row = ijk[:, 1] == 1
        field[(ijk[:, 0] == 1) & row] = -1e-200
        field[(ijk[:, 0] == 2) & row] = 1e-200
        x = field.clone().requires_grad_(True)
        v, _, _ = grid.marching_cubes(x, 0.0)
        (g,) = torch.autograd.grad(v.sum(), x, create_graph=True)
        (gg,) = torch.autograd.grad(g.square().sum(), x)
        self.assertTrue(torch.isfinite(gg).all())

    def test_snap_threshold_matches_kernel_literal(self):
        # MarchingCubes.cu compares against the float32 literal 1.0e-5f; the public docstring names it.
        self.assertEqual(_MC_SNAP_EPS, 9.999999747378752e-06)
        doc = fvdb.functional.marching_cubes_batch.__doc__
        assert doc is not None
        self.assertIn("``1e-5``", doc)

    def test_snapped_vertices_have_no_gradient(self):
        grid = fvdb.Grid.from_dense([4, 4, 4], voxel_size=0.1, device=_DEVICES[0])
        ijk = grid.ijk
        field = torch.where(ijk[:, 0] < 2, -1.0, 1.0).double()
        on_level = (ijk[:, 0] == 2) & (ijk[:, 1] == 1) & (ijk[:, 2] == 1)
        field[on_level] = 0.0  # exactly on the level: the kernel snaps these vertices to the voxel centre
        x = field.clone().requires_grad_(True)
        v, _, keys = grid.marching_cubes(x, 0.0)
        snapped_vertex = (keys[:, 1:] == on_level.nonzero()[0, 0]).any(dim=1)
        self.assertTrue(snapped_vertex.any())
        upstream = torch.zeros_like(v)
        upstream[snapped_vertex] = 1.0
        (grad,) = torch.autograd.grad(v, x, upstream)
        self.assertEqual(grad.abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "the half-precision level rounding differs only on CUDA")
    def test_half_field_snap_matches_kernel_on_cuda(self):
        # The kernel computes half(x - half(level)); x = half(0.1), level = 0.1 gives exactly 0 there and
        # snaps, but half(float(x) - 0.1) would not, which would give the snapped vertex a gradient.
        grid = fvdb.Grid.from_dense([4, 4, 4], voxel_size=0.1, device="cuda")
        ijk = grid.ijk
        field = torch.where(ijk[:, 0] < 2, -1.0, 1.0).half()
        on_level = (ijk[:, 0] == 2) & (ijk[:, 1] == 1) & (ijk[:, 2] == 1)
        field[on_level] = 0.1
        x = field.clone().requires_grad_(True)
        v, _, keys = grid.marching_cubes(x, 0.1)
        snapped_vertex = (keys[:, 1:] == on_level.nonzero()[0, 0]).any(dim=1)
        self.assertTrue(snapped_vertex.any())
        upstream = torch.zeros_like(v)
        upstream[snapped_vertex] = 1.0
        (grad,) = torch.autograd.grad(v, x, upstream)
        self.assertEqual(grad[on_level].abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "the backward kernel is CUDA only")
    def test_cuda_kernel_matches_torch_path(self):
        # Deterministic mode routes the backward through the torch formulation (index_add_) instead of
        # the VoxelBlockManager kernel; both must give the same gradient. Cases: a batch with mixed voxel
        # sizes, a sliced view of it (view-relative voxel offsets and VBMs), and a grid far from the
        # origin, where an edge taken as a difference of rounded world positions would lose precision.
        batch = self._batch("cuda")
        far = fvdb.GridBatch.from_dense(
            1, [10, 10, 10], voxel_sizes=0.01, origins=[1000.0, -500.0, 250.0], device="cuda"
        )
        far_centre = far.voxel_to_world(fvdb.JaggedTensor([torch.full((1, 3), 4.5, device="cuda")])).jdata
        cases = {
            "batch": (batch, self._batch_field(batch)),
            "slice": (batch[1:], self._batch_field(batch)[batch.num_voxels_at(0) :]),
            "far from origin": (far, _sphere_field(far, far_centre, 0.03)),
        }
        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        for name, (grid, base) in cases.items():
            for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5), (torch.float16, 1e-2)):
                for shape in ("flat", "column"):
                    with self.subTest(case=name, dtype=dtype, shape=shape):
                        field = base.to(dtype)
                        if shape == "column":
                            field = field[:, None]
                        x = field.clone().requires_grad_(True)
                        v, _, _ = grid.marching_cubes(grid.jagged_like(x), 0.01 * float(base.abs().max()))
                        self.assertGreater(v.jdata.shape[0], 0)
                        upstream = torch.randn_like(v.jdata)
                        with mock.patch.object(
                            _fvdb_cpp, "marching_cubes_backward", wraps=_fvdb_cpp.marching_cubes_backward
                        ) as kernel:
                            (kernel_grad,) = torch.autograd.grad(v.jdata, x, upstream, retain_graph=True)
                            self.assertEqual(kernel.call_count, 1)
                            torch.use_deterministic_algorithms(True, warn_only=True)
                            try:
                                (torch_grad,) = torch.autograd.grad(v.jdata, x, upstream)
                            finally:
                                torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
                            self.assertEqual(kernel.call_count, 1)  # the torch path did not call it
                        self.assertEqual(kernel_grad.shape, field.shape)
                        self.assertEqual(kernel_grad.dtype, dtype)
                        scale = torch_grad.abs().max().item()
                        self.assertGreater(scale, 0.0)
                        self.assertLess((kernel_grad - torch_grad).abs().max().item() / scale, tol)

    def test_float32_field(self):
        grid = self._batch(_DEVICES[0])
        field = self._batch_field(grid).float().requires_grad_(True)
        v, _, _ = grid.marching_cubes(grid.jagged_like(field), 0.0)
        self.assertEqual(v.jdata.dtype, torch.float32)
        v.jdata.sum().backward()
        assert field.grad is not None
        self.assertEqual(field.grad.dtype, torch.float32)
        self.assertTrue(torch.isfinite(field.grad).all())

    def test_no_autograd_history_without_requires_grad(self):
        grid = self._batch(_DEVICES[0])
        field = self._batch_field(grid)
        v, _, _ = grid.marching_cubes(grid.jagged_like(field), 0.0)
        self.assertIsNone(v.jdata.grad_fn)
        with torch.no_grad():
            v, _, _ = grid.marching_cubes(grid.jagged_like(field.clone().requires_grad_(True)), 0.0)
        self.assertIsNone(v.jdata.grad_fn)

    def test_faces_and_keys_unchanged(self):
        grid = self._batch(_DEVICES[0])
        field = self._batch_field(grid)
        v0, f0, k0 = grid.marching_cubes(grid.jagged_like(field), 0.0)
        v1, f1, k1 = grid.marching_cubes(grid.jagged_like(field.clone().requires_grad_(True)), 0.0)
        # The kernel deduplicates vertices with index_put_ over duplicate indices, whose write order is
        # not deterministic, so vertices agree to rounding rather than bitwise.
        self.assertLess((v0.jdata - v1.jdata.detach()).abs().max().item(), 1e-12)
        self.assertTrue(torch.equal(f0.jdata, f1.jdata))
        self.assertTrue(torch.equal(k0.jdata, k1.jdata))
        self.assertTrue(torch.equal(v0.joffsets, v1.joffsets))


if __name__ == "__main__":
    unittest.main()
