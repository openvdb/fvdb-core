# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Gradient of ray_implicit_intersection hit times with respect to the grid scalars."""

import unittest
from unittest import mock

import torch
from parameterized import parameterized

import fvdb
import fvdb.functional as F
from fvdb import _fvdb_cpp

_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _dense_grid(device: str, n: int = 8, voxel_size: float = 0.1, origin=(0.0, 0.0, 0.0)) -> fvdb.Grid:
    r = torch.arange(-n, n, device=device)
    ijk = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3).int()
    return fvdb.Grid.from_ijk(ijk, voxel_size=voxel_size, origin=origin)


def _sphere(grid: fvdb.Grid, radius: float, dtype=torch.float64) -> torch.Tensor:
    """Signed distance to a sphere at the grid origin, kept at least 1e-3 from zero (gradcheck steps
    must not flip a sign, which would change which voxels bracket the hit)."""
    xyz = grid.voxel_to_world(grid.ijk.double()) - grid.origin.double().to(grid.device)
    s = xyz.norm(dim=-1) - radius
    s = torch.where(s.abs() < 1e-3, torch.full_like(s, 1e-3), s)
    return s.to(dtype)


def _rays(grid: fvdb.Grid, n: int, seed: int, dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """Rays from outside the grid aimed near its origin."""
    gen = torch.Generator().manual_seed(seed)
    centre = grid.origin.double().cpu()
    d = torch.randn(n, 3, generator=gen, dtype=torch.float64)
    d = d / d.norm(dim=-1, keepdim=True)
    target = centre + 0.1 * torch.randn(n, 3, generator=gen, dtype=torch.float64)
    o = target - 2.0 * d
    return o.to(grid.device, dtype), d.to(grid.device, dtype)


class TestRayImplicitIntersectionGrad(unittest.TestCase):
    @parameterized.expand(_DEVICES)
    def test_gradcheck(self, device):
        grid = _dense_grid(device)
        s = _sphere(grid, 0.42).requires_grad_()
        o, d = _rays(grid, 40, seed=0)
        self.assertTrue(bool((F.ray_implicit_intersection_single(grid, o, d, s) > 0).all()))
        fn = lambda scalars: F.ray_implicit_intersection_single(grid, o, d, scalars)  # noqa: E731
        self.assertTrue(torch.autograd.gradcheck(fn, (s,)))
        self.assertTrue(torch.autograd.gradgradcheck(fn, (s,)))

    @parameterized.expand([(dev, dt) for dev in _DEVICES for dt in (torch.float32, torch.float64)])
    def test_hit_time_interpolates_at_any_voxel_size(self, device, dtype):
        # Regression: double-precision rays used to snap every hit to bracket-entry time unless
        # the voxel boundaries were float-representable (voxel size 1 or 1/8 worked, 0.1 did not),
        # because the voxel walk rounded exit times to float before the contiguity test.
        for voxel_size in (0.1, 0.125, 0.37):
            grid = _dense_grid(device, voxel_size=voxel_size)
            x = grid.voxel_to_world(grid.ijk.to(dtype))[:, 0]
            s = x + 4.2 * voxel_size  # zero on the plane x = -4.2 voxels, linear in x
            o = torch.tensor([[-20.0 * voxel_size, 0.3 * voxel_size, 0.2 * voxel_size]], dtype=dtype, device=device)
            d = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype, device=device)
            t = F.ray_implicit_intersection_single(grid, o, d, s)
            # Snapping would be off by 0.3 voxels; the grid's float32 transform limits even float64
            # to about 1e-7 relative.
            self.assertAlmostEqual(float(t[0]), 15.8 * voxel_size, delta=2e-4 * voxel_size, msg=f"{voxel_size}")

    @parameterized.expand(_DEVICES)
    def test_gradient_touches_the_two_bracketing_voxels(self, device):
        grid = _dense_grid(device)
        s = _sphere(grid, 0.42).requires_grad_()
        o, d = _rays(grid, 1, seed=1)
        t = F.ray_implicit_intersection_single(grid, o, d, s)
        (g,) = torch.autograd.grad(t.sum(), s)
        nz = g.nonzero().flatten()
        self.assertEqual(nz.numel(), 2)
        # The two voxels straddle the surface.
        self.assertLess(float(s[nz[0]] * s[nz[1]]), 0.0)

    @parameterized.expand(_DEVICES)
    def test_batch_reads_each_grids_own_scalars(self, device):
        # Regression: every grid after the first used to read the first grid's scalars.
        small, big = _dense_grid(device), _dense_grid(device, voxel_size=0.08, origin=(0.3, -0.2, 0.1))
        batch = fvdb.GridBatch.from_ijk(
            fvdb.JaggedTensor([small.ijk, big.ijk]),
            voxel_sizes=[small.voxel_size.tolist(), big.voxel_size.tolist()],
            origins=[small.origin.tolist(), big.origin.tolist()],
        )
        s_small, s_big = _sphere(small, 0.3), _sphere(big, 0.55)
        (o0, d0), (o1, d1) = _rays(small, 20, seed=2), _rays(big, 30, seed=3)
        scalars = torch.cat([s_small, s_big]).requires_grad_()
        out = F.ray_implicit_intersection_batch(
            batch,
            fvdb.JaggedTensor([o0, o1]),
            fvdb.JaggedTensor([d0, d1]),
            batch.jagged_like(scalars),
        )
        a = s_small.clone().requires_grad_()
        b = s_big.clone().requires_grad_()
        ta = F.ray_implicit_intersection_single(small, o0, d0, a)
        tb = F.ray_implicit_intersection_single(big, o1, d1, b)
        torch.testing.assert_close(out.jdata, torch.cat([ta, tb]))
        g = torch.randn_like(out.jdata)
        (gs,) = torch.autograd.grad(out.jdata, scalars, g)
        ga, gb = torch.autograd.grad([ta, tb], [a, b], [g[:20], g[20:]])
        torch.testing.assert_close(gs, torch.cat([ga, gb]))

    @parameterized.expand(_DEVICES)
    def test_gap_and_miss_get_no_gradient(self, device):
        grid = _dense_grid(device)
        s = _sphere(grid, 0.42)
        o = torch.tensor([[-2.0, 0.01, 0.02], [-2.0, 5.0, 5.0]], dtype=torch.float64, device=device)
        d = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device=device)
        # The first ray crosses the surface between voxels (-5, 0, 0) and (-4, 0, 0). NaN out the
        # outside one: the hit then follows a gap and snaps to bracket-entry time, which does not
        # depend on the scalars.
        outside = int(grid.ijk_to_index(torch.tensor([[-5, 0, 0]], device=device)).item())
        self.assertGreater(float(s[outside]), 0.0)
        s_gap = s.clone()
        s_gap[outside] = float("nan")
        s_gap.requires_grad_()
        t = F.ray_implicit_intersection_single(grid, o, d, s_gap)
        self.assertAlmostEqual(float(t[0]), 1.55, delta=1e-6)  # entry into voxel -4 at x = -0.45
        self.assertEqual(float(t[1]), -1.0)  # misses the grid
        (g,) = torch.autograd.grad(t.sum(), s_gap)
        self.assertEqual(int(g.count_nonzero()), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_backward_needs_no_synchronization(self):
        grid = _dense_grid("cuda")
        s = _sphere(grid, 0.42).requires_grad_()
        o, d = _rays(grid, 64, seed=4)
        t = F.ray_implicit_intersection_single(grid, o, d, s)
        g = torch.randn_like(t)
        torch.cuda.set_sync_debug_mode("error")
        try:
            torch.autograd.grad(t, s, g)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_reduced_precision_matches_double(self):
        grid = _dense_grid("cuda")
        o, d = _rays(grid, 64, seed=5)
        s64 = _sphere(grid, 0.42).requires_grad_()
        (expected,) = torch.autograd.grad(F.ray_implicit_intersection_single(grid, o, d, s64).sum(), s64)
        for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 3e-2)):
            s = s64.detach().to(dtype).requires_grad_()
            t = F.ray_implicit_intersection_single(grid, o.to(dtype), d.to(dtype), s)
            (got,) = torch.autograd.grad(t.sum(), s)
            self.assertEqual(got.dtype, dtype)
            err = float((got.double() - expected).abs().max() / expected.abs().max())
            self.assertLess(err, tol, str(dtype))

    @parameterized.expand(_DEVICES)
    def test_no_grad_path_uses_plain_op(self, device):
        grid = _dense_grid(device)
        s = _sphere(grid, 0.42)
        o, d = _rays(grid, 8, seed=6)
        with mock.patch.object(
            _fvdb_cpp, "ray_implicit_intersection_with_hits", wraps=_fvdb_cpp.ray_implicit_intersection_with_hits
        ) as with_hits:
            t = F.ray_implicit_intersection_single(grid, o, d, s)
            self.assertFalse(t.requires_grad)
            self.assertEqual(with_hits.call_count, 0)
            trainable = s.clone().requires_grad_()
            with torch.no_grad():  # evaluation with trainable scalars records no hits either
                t_eval = F.ray_implicit_intersection_single(grid, o, d, trainable)
            self.assertEqual(with_hits.call_count, 0)
            t_grad = F.ray_implicit_intersection_single(grid, o, d, trainable)
            self.assertEqual(with_hits.call_count, 1)
        torch.testing.assert_close(t, t_grad.detach())
        torch.testing.assert_close(t, t_eval)

    @parameterized.expand(_DEVICES)
    def test_empty_grid_backward(self, device):
        grid = fvdb.Grid.from_zero_voxels(device=device)
        s = torch.zeros(0, dtype=torch.float64, device=device, requires_grad=True)
        o = torch.zeros(3, 3, dtype=torch.float64, device=device)
        d = torch.tensor([[1.0, 0.0, 0.0]] * 3, dtype=torch.float64, device=device)
        t = F.ray_implicit_intersection_single(grid, o, d, s)
        self.assertEqual(t.tolist(), [-1.0, -1.0, -1.0])
        (g,) = torch.autograd.grad(t.sum(), s)
        self.assertEqual(g.shape, (0,))

    @parameterized.expand(_DEVICES)
    def test_invalid_eps_raises(self, device):
        grid = _dense_grid(device)
        s = _sphere(grid, 0.42)
        o, d = _rays(grid, 4, seed=9)
        for scalars in (s, s.clone().requires_grad_()):  # plain and autograd entry points
            for eps in (-1e-3, float("nan")):
                with self.assertRaises(ValueError, msg=f"{eps} {scalars.requires_grad}"):
                    F.ray_implicit_intersection_single(grid, o, d, scalars, eps=eps)

    @parameterized.expand(_DEVICES)
    def test_batch_size_mismatch_raises(self, device):
        grid = _dense_grid(device)
        batch = fvdb.GridBatch.from_ijk(fvdb.JaggedTensor([grid.ijk, grid.ijk]), voxel_sizes=0.1)
        o, d = _rays(grid, 4, seed=8)
        s = torch.cat([_sphere(grid, 0.42)] * 2)
        with self.assertRaises(ValueError):
            F.ray_implicit_intersection_batch(
                batch, fvdb.JaggedTensor([o, o, o]), fvdb.JaggedTensor([d, d, d]), batch.jagged_like(s)
            )

    @parameterized.expand(_DEVICES)
    def test_grid_methods_propagate_gradient(self, device):
        grid = _dense_grid(device)
        s = _sphere(grid, 0.42).requires_grad_()
        o, d = _rays(grid, 8, seed=7)
        t = grid.ray_implicit_intersection(o, d, s)
        (g,) = torch.autograd.grad(t.sum(), s)
        self.assertGreater(int(g.count_nonzero()), 0)
        batch = fvdb.GridBatch.from_ijk(fvdb.JaggedTensor([grid.ijk]), voxel_sizes=grid.voxel_size.tolist())
        tb = batch.ray_implicit_intersection(fvdb.JaggedTensor([o]), fvdb.JaggedTensor([d]), batch.jagged_like(s))
        (gb,) = torch.autograd.grad(tb.jdata.sum(), s)
        torch.testing.assert_close(gb, g)


if __name__ == "__main__":
    unittest.main()
