# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Gradients of sample_{trilinear,bezier} and splat_{trilinear,bezier} with respect to the points."""

import unittest

import torch
from parameterized import parameterized

import fvdb
import fvdb.functional as F
from fvdb import _fvdb_cpp

_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
_STENCILS = ["trilinear", "bezier"]
_SAMPLE = {"trilinear": F.sample_trilinear_single, "bezier": F.sample_bezier_single}
_SAMPLE_BATCH = {"trilinear": F.sample_trilinear_batch, "bezier": F.sample_bezier_batch}
_SPLAT = {"trilinear": F.splat_trilinear_single, "bezier": F.splat_bezier_single}
_SPLAT_BATCH = {"trilinear": F.splat_trilinear_batch, "bezier": F.splat_bezier_batch}


def _bezier(x: torch.Tensor) -> torch.Tensor:
    # BezierInterpolationIterator's weight, piece for piece.
    return torch.where(
        (x >= -1.5) & (x < -0.5),
        (x + 1.5) ** 2,
        torch.where(
            (x >= -0.5) & (x < 0.5),
            -2 * x * x + 1.5,
            torch.where((x >= 0.5) & (x < 1.5), (x - 1.5) ** 2, torch.zeros_like(x)),
        ),
    )


def _stencil(grid: fvdb.Grid, points: torch.Tensor, stencil: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Voxel indices (-1 if inactive) and weights, (M, K) each, differentiable in ``points``."""
    xyz = (points.double() - grid.origin.double().to(points.device)) / grid.voxel_size.double().to(points.device)
    if stencil == "trilinear":
        base = torch.floor(xyz.detach())
        offsets = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=points.device)
        u = xyz - base
        w = torch.ones(points.shape[0], 8, dtype=torch.float64, device=points.device)
        for d in range(3):
            o = offsets[:, d].double()
            w = w * (o * u[:, d : d + 1] + (1 - o) * (1 - u[:, d : d + 1]))
    else:
        base = torch.floor(xyz.detach() + 0.5)  # nanovdb Vec3::round
        offsets = torch.tensor(
            [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], device=points.device
        )
        u = xyz - base
        w = torch.ones(points.shape[0], 27, dtype=torch.float64, device=points.device)
        for d in range(3):
            w = w * _bezier(u[:, d : d + 1] - offsets[:, d].double())
    ijk = (base.long()[:, None, :] + offsets[None]).reshape(-1, 3)
    index = grid.ijk_to_index(ijk.int()).reshape(points.shape[0], -1).long()
    return index, w


def _reference_sample(grid: fvdb.Grid, points: torch.Tensor, data: torch.Tensor, stencil: str) -> torch.Tensor:
    index, w = _stencil(grid, points, stencil)
    w = torch.where(index >= 0, w, torch.zeros_like(w))
    flat = data.double().reshape(data.shape[0], -1)
    gathered = flat[index.clamp(min=0)]  # (M, K, C)
    return (w[..., None] * gathered).sum(1).reshape(points.shape[0], *data.shape[1:])


def _reference_splat(grid: fvdb.Grid, points: torch.Tensor, data: torch.Tensor, stencil: str) -> torch.Tensor:
    index, w = _stencil(grid, points, stencil)
    w = torch.where(index >= 0, w, torch.zeros_like(w))
    flat = data.double().reshape(data.shape[0], -1)
    out = torch.zeros(grid.num_voxels, flat.shape[1], dtype=torch.float64, device=points.device)
    out = out.index_add(0, index.clamp(min=0).reshape(-1), (w[..., None] * flat[:, None, :]).reshape(-1, flat.shape[1]))
    return out.reshape(grid.num_voxels, *data.shape[1:])


def _grid(device: str, seed: int = 0, voxel_size=0.1, origin=(0.05, -0.1, 0.2)) -> fvdb.Grid:
    gen = torch.Generator().manual_seed(seed)
    r = torch.arange(-5, 6)
    ijk = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    keep = torch.rand(ijk.shape[0], generator=gen) < 0.8  # inactive voxels inside the box too
    return fvdb.Grid.from_ijk(ijk[keep].int().to(device), voxel_size=voxel_size, origin=origin)


def _points(grid: fvdb.Grid, n: int, seed: int, dtype=torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    vox = (torch.rand(n, 3, generator=gen, dtype=torch.float64) * 13 - 6.5).to(grid.device)  # some outside
    return (vox * grid.voxel_size.double().to(grid.device) + grid.origin.double().to(grid.device)).to(dtype)


class TestSampleSplatPointsGrad(unittest.TestCase):
    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_sample_gradient_matches_reference(self, device, stencil):
        grid = _grid(device)
        data = torch.randn(grid.num_voxels, 5, dtype=torch.float64, device=device, requires_grad=True)
        pts = _points(grid, 300, seed=1).requires_grad_()
        out = _SAMPLE[stencil](grid, pts, data)
        ref_pts = pts.detach().clone().requires_grad_()
        ref_data = data.detach().clone().requires_grad_()
        ref = _reference_sample(grid, ref_pts, ref_data, stencil)
        torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)
        g = torch.randn_like(out)
        gp, gd = torch.autograd.grad(out, (pts, data), g)
        rp, rd = torch.autograd.grad(ref, (ref_pts, ref_data), g)
        torch.testing.assert_close(gp, rp, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(gd, rd, rtol=1e-10, atol=1e-10)

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_sample_point_gradient_with_trailing_data_shape(self, device, stencil):
        # Data that does not require grad, so only the point gradient runs (the data backward,
        # splat_*, does not take more than one trailing dimension).
        grid = _grid(device)
        data = torch.randn(grid.num_voxels, 2, 3, dtype=torch.float64, device=device)
        pts = _points(grid, 100, seed=13).requires_grad_()
        out = _SAMPLE[stencil](grid, pts, data)
        self.assertEqual(out.shape, (100, 2, 3))
        g = torch.randn_like(out)
        (gp,) = torch.autograd.grad(out, pts, g)
        ref_pts = pts.detach().clone().requires_grad_()
        (rp,) = torch.autograd.grad(_reference_sample(grid, ref_pts, data, stencil), ref_pts, g)
        torch.testing.assert_close(gp, rp, rtol=1e-9, atol=1e-9)

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_splat_gradient_matches_reference(self, device, stencil):
        grid = _grid(device)
        pts = _points(grid, 300, seed=2).requires_grad_()
        pdata = torch.randn(300, 4, dtype=torch.float64, device=device, requires_grad=True)
        out = _SPLAT[stencil](grid, pts, pdata)
        ref_pts = pts.detach().clone().requires_grad_()
        ref_pdata = pdata.detach().clone().requires_grad_()
        ref = _reference_splat(grid, ref_pts, ref_pdata, stencil)
        torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)
        g = torch.randn_like(out)
        gp, gd = torch.autograd.grad(out, (pts, pdata), g)
        rp, rd = torch.autograd.grad(ref, (ref_pts, ref_pdata), g)
        torch.testing.assert_close(gp, rp, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(gd, rd, rtol=1e-10, atol=1e-10)

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_gradcheck(self, device, stencil):
        grid = _grid(device, seed=3)
        pts = _points(grid, 40, seed=4).requires_grad_()
        data = torch.randn(grid.num_voxels, 3, dtype=torch.float64, device=device, requires_grad=True)
        pdata = torch.randn(40, 3, dtype=torch.float64, device=device, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda p, d: _SAMPLE[stencil](grid, p, d), (pts, data)))
        self.assertTrue(torch.autograd.gradcheck(lambda p, d: _SPLAT[stencil](grid, p, d), (pts, pdata)))

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_batch_matches_single_grids(self, device, stencil):
        # Different voxel sizes and origins per grid: the gradient goes through each grid's transform.
        grids = [_grid(device, seed=5), _grid(device, seed=6, voxel_size=(0.25, 0.05, 0.1), origin=(-1.0, 2.0, 0.5))]
        batch = fvdb.GridBatch.from_ijk(
            fvdb.JaggedTensor([g.ijk for g in grids]),
            voxel_sizes=[g.voxel_size.tolist() for g in grids],
            origins=[g.origin.tolist() for g in grids],
        )
        pts = [_points(g, 50 + 30 * i, seed=7 + i) for i, g in enumerate(grids)]
        data = [torch.randn(g.num_voxels, 2, dtype=torch.float64, device=device) for g in grids]
        pdata = [torch.randn(p.shape[0], 2, dtype=torch.float64, device=device) for p in pts]

        jp = fvdb.JaggedTensor([p.clone().requires_grad_() for p in pts])
        jp_leaf = jp.jdata.detach().requires_grad_()
        jp = jp.jagged_like(jp_leaf)
        out = _SAMPLE_BATCH[stencil](batch, jp, fvdb.JaggedTensor(data))
        splat = _SPLAT_BATCH[stencil](batch, jp, fvdb.JaggedTensor(pdata))
        g_out = torch.randn_like(out.jdata)
        g_splat = torch.randn_like(splat.jdata)
        (gp,) = torch.autograd.grad([out.jdata, splat.jdata], (jp_leaf,), [g_out, g_splat])

        expected = []
        o_out = o_splat = 0
        for i, g in enumerate(grids):
            p = pts[i].clone().requires_grad_()
            n = p.shape[0]
            s = _SAMPLE[stencil](g, p, data[i])
            sp = _SPLAT[stencil](g, p, pdata[i])
            (e,) = torch.autograd.grad(
                [s, sp], (p,), [g_out[o_out : o_out + n], g_splat[o_splat : o_splat + g.num_voxels]]
            )
            expected.append(e)
            o_out += n
            o_splat += g.num_voxels
        torch.testing.assert_close(gp, torch.cat(expected), rtol=1e-10, atol=1e-10)

    @parameterized.expand(_STENCILS)
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_reduced_precision_matches_double(self, stencil):
        grid = _grid("cuda", seed=8)
        pts64 = _points(grid, 200, seed=9)
        data64 = torch.randn(grid.num_voxels, 8, dtype=torch.float64, device="cuda")
        g64 = torch.randn(200, 8, dtype=torch.float64, device="cuda")
        (expected,) = torch.autograd.grad(_SAMPLE[stencil](grid, pts64.requires_grad_(), data64), pts64, g64)
        for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 3e-2)):
            p = pts64.detach().to(dtype).requires_grad_()
            (got,) = torch.autograd.grad(_SAMPLE[stencil](grid, p, data64.to(dtype)), p, g64.to(dtype))
            self.assertEqual(got.dtype, dtype)
            scale = expected.abs().max()
            self.assertLess(float((got.double() - expected).abs().max() / scale), tol, str(dtype))

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_points_without_grad_unchanged(self, device, stencil):
        grid = _grid(device)
        pts = _points(grid, 100, seed=10)
        data = torch.randn(grid.num_voxels, 3, dtype=torch.float64, device=device)
        self.assertFalse(_SAMPLE[stencil](grid, pts, data).requires_grad)
        out = _SAMPLE[stencil](grid, pts, data.requires_grad_())
        self.assertTrue(out.requires_grad)
        (gd,) = torch.autograd.grad(out.sum(), data)
        ref_data = data.detach().clone().requires_grad_()
        (rd,) = torch.autograd.grad(_reference_sample(grid, pts, ref_data, stencil).sum(), ref_data)
        torch.testing.assert_close(gd, rd, rtol=1e-10, atol=1e-10)

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_data_only_graph_saves_nothing(self, device, stencil):
        # Without point gradients nothing is saved, so the output can be reused after a backward
        # that did not retain the graph (as before points were differentiable).
        grid = _grid(device)
        pts = _points(grid, 50, seed=16)
        data = torch.randn(grid.num_voxels, 2, dtype=torch.float64, device=device, requires_grad=True)
        out = _SAMPLE[stencil](grid, pts, data)
        splat = _SPLAT[stencil](grid, pts, data[: pts.shape[0]])
        out.sum().backward()
        out.sum().backward()
        splat.sum().backward()
        splat.sum().backward()

    @parameterized.expand(_DEVICES)
    def test_grid_methods_propagate_point_gradient(self, device):
        grid = _grid(device)
        pts = _points(grid, 60, seed=11).requires_grad_()
        data = torch.randn(grid.num_voxels, 2, dtype=torch.float64, device=device)
        for out in (
            grid.sample_trilinear(pts, data),
            grid.sample_bezier(pts, data),
            grid.splat_trilinear(pts, data[: pts.shape[0]].clone()),
            grid.splat_bezier(pts, data[: pts.shape[0]].clone()),
        ):
            self.assertTrue(out.requires_grad)
            (gp,) = torch.autograd.grad(out.sum(), pts)
            self.assertTrue(bool(gp.abs().sum() > 0))

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_second_backward_raises(self, device, stencil):
        # e.g. an eikonal penalty on the point gradient of a sampled SDF: raise, not drop the term
        grid = _grid(device)
        pts = _points(grid, 20, seed=14).requires_grad_()
        data = torch.randn(grid.num_voxels, 1, dtype=torch.float64, device=device)
        for out in (_SAMPLE[stencil](grid, pts, data), _SPLAT[stencil](grid, pts, data[: pts.shape[0]].clone())):
            (gp,) = torch.autograd.grad(out.sum(), pts, create_graph=True)
            torch.testing.assert_close(gp, torch.autograd.grad(out.sum(), pts, retain_graph=True)[0])
            with self.assertRaisesRegex(RuntimeError, "second derivatives are not supported"):
                ((gp.norm(dim=-1) - 1) ** 2).sum().backward()
        # create_graph alone (no second backward through these gradients) still works
        out = _SAMPLE[stencil](grid, pts, data.clone().requires_grad_())
        torch.autograd.grad(out.sum(), pts, create_graph=True)

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_second_order_through_data(self, device, stencil):
        grid = _grid(device)
        pts = _points(grid, 20, seed=17).requires_grad_()
        data = torch.randn(grid.num_voxels, 1, dtype=torch.float64, device=device, requires_grad=True)
        # Penalty on the point gradient, differentiated w.r.t. the data (a learned SDF): the point
        # gradient contracts the data, so this second derivative is real and must raise.
        (gp,) = torch.autograd.grad(_SAMPLE[stencil](grid, pts, data).sum(), pts, create_graph=True)
        with self.assertRaisesRegex(RuntimeError, "second derivatives are not supported"):
            torch.autograd.grad(((gp.norm(dim=-1) - 1) ** 2).sum(), data)
        # The data gradient of a sum does not depend on the data, so its derivative w.r.t. the data
        # is zero and must not raise.
        (gd,) = torch.autograd.grad(_SAMPLE[stencil](grid, pts, data).sum(), data, create_graph=True)
        (second,) = torch.autograd.grad((gd**2).sum(), data, allow_unused=True)
        self.assertIsNone(second)
        # The data gradient depends on the points.
        with self.assertRaisesRegex(RuntimeError, "second derivatives are not supported"):
            torch.autograd.grad(gd.sum(), pts)
        # Data-only graph with an incoming gradient that depends on the data: raise.
        out = _SAMPLE[stencil](grid, pts.detach(), data)
        (gd,) = torch.autograd.grad((out**2).sum(), data, create_graph=True)
        with self.assertRaisesRegex(RuntimeError, "second derivatives are not supported"):
            gd.sum().backward()

    @parameterized.expand([(d, s) for d in _DEVICES for s in _STENCILS])
    def test_second_order_through_splat_data(self, device, stencil):
        grid = _grid(device)
        pts = _points(grid, 20, seed=18).requires_grad_()
        pdata = torch.randn(20, 1, dtype=torch.float64, device=device, requires_grad=True)
        # The point gradient contracts the point data: raise.
        (gp,) = torch.autograd.grad(_SPLAT[stencil](grid, pts, pdata).sum(), pts, create_graph=True)
        with self.assertRaisesRegex(RuntimeError, "second derivatives are not supported"):
            torch.autograd.grad(((gp.norm(dim=-1) - 1) ** 2).sum(), pdata)
        # The point-data gradient does not depend on the point data (zero, no raise) but does depend
        # on the points (raise).
        (gd,) = torch.autograd.grad(_SPLAT[stencil](grid, pts, pdata).sum(), pdata, create_graph=True)
        (second,) = torch.autograd.grad((gd**2).sum(), pdata, allow_unused=True, retain_graph=True)
        self.assertIsNone(second)
        with self.assertRaisesRegex(RuntimeError, "second derivatives are not supported"):
            torch.autograd.grad(gd.sum(), pts)

    @parameterized.expand(_DEVICES)
    def test_points_grad_op_checks_list_count(self, device):
        grid = _grid(device)
        pts = _points(grid, 10, seed=15)
        data = torch.randn(grid.num_voxels, 2, dtype=torch.float64, device=device)
        weights = torch.randn(10, 2, dtype=torch.float64, device=device)
        # The kernel indexes grids by tensor, so two tensors on a one-grid batch must be rejected,
        # whether they are two outer lists or one list of lists.
        for jt in (fvdb.JaggedTensor([pts[:5], pts[5:]]), fvdb.JaggedTensor([[pts[:5], pts[5:]]])):
            for op in (_fvdb_cpp.sample_trilinear_points_grad, _fvdb_cpp.sample_bezier_points_grad):
                with self.assertRaisesRegex(ValueError, "more tensors than the grid batch has grids"):
                    op(grid.data, jt._impl, data, weights)

    @parameterized.expand(_DEVICES)
    def test_forwards_check_tensor_count(self, device):
        grid = _grid(device)
        pts = _points(grid, 10, seed=19)
        data = torch.randn(grid.num_voxels, 2, dtype=torch.float64, device=device)
        pdata = torch.randn(10, 2, dtype=torch.float64, device=device)
        jt = fvdb.JaggedTensor([[pts[:5], pts[5:]]])  # two tensors, one grid
        for op, arg in (
            (_fvdb_cpp.sample_trilinear, data),
            (_fvdb_cpp.sample_bezier, data),
            (_fvdb_cpp.sample_trilinear_with_grad, data),
            (_fvdb_cpp.sample_bezier_with_grad, data),
            (_fvdb_cpp.sample_nearest, data),
            (_fvdb_cpp.splat_trilinear, pdata),
            (_fvdb_cpp.splat_bezier, pdata),
        ):
            with self.assertRaisesRegex(ValueError, "more tensors than the grid batch has grids"):
                op(grid.data, jt._impl, arg)

    @parameterized.expand(_DEVICES)
    def test_sample_nearest_points_get_no_gradient(self, device):
        grid = _grid(device)
        pts = _points(grid, 30, seed=12).requires_grad_()
        data = torch.randn(grid.num_voxels, 2, dtype=torch.float64, device=device)
        self.assertFalse(F.sample_nearest_single(grid, pts, data).requires_grad)


if __name__ == "__main__":
    unittest.main()
