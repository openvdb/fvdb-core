# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import re
import unittest
from pathlib import Path

import torch

import fvdb

# Mirrors kMaxChunkVoxels in src/fvdb/detail/ops/DualContour.cu: grids are meshed in chunks of
# consecutive grids holding at most this many voxels.
_DC_MAX_CHUNK_VOXELS = 1 << 22


def _dense_cube_grid(vx: float, half: int, device: torch.device) -> "fvdb.Grid":
    """A dense (2*half+1)^3 cube grid built by placing one point at each voxel centre."""
    rng = torch.arange(-half, half + 1, device=device, dtype=torch.float32)
    ii, jj, kk = torch.meshgrid(rng, rng, rng, indexing="ij")
    ijk = torch.stack([ii, jj, kk], dim=-1).reshape(-1, 3)
    return fvdb.Grid.from_points(ijk * vx, voxel_size=vx)


def _edge_stats(faces: torch.Tensor, num_verts: int):
    """(num_edges, boundary_edges, nonmanifold_edges) from a triangle list, on-device."""
    f = faces.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], dim=0)
    key = torch.minimum(e[:, 0], e[:, 1]) * num_verts + torch.maximum(e[:, 0], e[:, 1])
    counts = key.unique(return_counts=True)[1]
    return int(counts.shape[0]), int((counts == 1).sum()), int((counts > 2).sum())


class DualContourTests(unittest.TestCase):
    def setUp(self):
        """Build the shared fixture: a dense cube grid sampling an analytic sphere SDF, then a clean
        narrow-band SDF on a pruned band grid (``mesh_grid`` / ``phi``) -- the kind of input dual
        contouring is meant to consume."""
        if not torch.cuda.is_available():
            self.skipTest("dual_contour requires a CUDA device")
        torch.manual_seed(0)
        self.device = torch.device("cuda:0")
        self.vx = 0.05
        self.R = 0.3
        self.band = 3
        self.bw = self.band * self.vx
        self.grid = _dense_cube_grid(self.vx, half=12, device=self.device)
        self.analytic = (self.grid.ijk.float() * self.vx).norm(dim=1) - self.R
        # a clean narrow-band SDF on a pruned band grid (what DC is meant to consume)
        self.mesh_grid, self.phi = self.grid.rebuild_narrow_band(self.analytic.clamp(-self.bw, self.bw), band=self.band)

    def test_dc_composes_with_reinitialize_and_rebuild_narrow_band(self):
        """Dual contouring composes with the SDF ops that produce its input: meshing the output of
        ``reinitialize_sdf`` (topology preserved) and of ``rebuild_narrow_band(pad=True)`` (re-banded /
        pruned grid) both produce non-empty meshes."""
        # reinitialize_sdf keeps topology; the dense cube has a thick band -> DC meshes it
        phi_re = self.grid.reinitialize_sdf(self.analytic.clamp(-self.bw, self.bw), band=self.band)
        v, f, _ = self.grid.dual_contour(phi_re, level=0.0)
        self.assertGreater(v.shape[0], 0)
        self.assertGreater(f.shape[0], 0)
        # rebuild the narrow band with padding then DC
        g2, phi2 = self.grid.rebuild_narrow_band(self.analytic.clamp(-self.bw, self.bw), band=self.band, pad=True)
        v2, f2, _ = g2.dual_contour(phi2, level=0.0)
        self.assertGreater(v2.shape[0], 0)
        self.assertGreater(f2.shape[0], 0)

    def test_dc_extent_matches_marching_cubes(self):
        """Dual contouring traces the same isosurface as marching cubes: the two meshes' bounding
        boxes agree to within a voxel or two. A cross-implementation sanity check -- the precise
        surface location is pinned analytically by the planar and sphere-radius tests."""
        v_dc, _, _ = self.mesh_grid.dual_contour(self.phi, level=0.0)
        v_mc, _, _ = self.mesh_grid.marching_cubes(self.phi, level=0.0)
        # different algorithms, but both trace the same isosurface -> same bounding box (within a voxel)
        self.assertTrue(torch.allclose(v_dc.amin(0), v_mc.amin(0), atol=2 * self.vx))
        self.assertTrue(torch.allclose(v_dc.amax(0), v_mc.amax(0), atol=2 * self.vx))

    def test_dc_batch_matches_single(self):
        """A batched dual_contour matches running each grid on its own: for every grid in the batch
        the per-grid vertex/face counts and vertex positions match the single-grid result, and face
        indices stay grid-local (max index < that grid's vertex count). Exercises the non-decimated
        path, whose vertex order is deterministic (stable surface-cell compaction)."""
        vx = self.vx
        gb = fvdb.GridBatch.from_points(
            fvdb.JaggedTensor([self._cube_points(vx, 12), self._cube_points(vx, 10)]),
            voxel_sizes=vx,
        )
        analytic = (gb.ijk.jdata.float() * vx).norm(dim=1) - self.R
        gb2, phi_b = gb.rebuild_narrow_band(gb.jagged_like(analytic.clamp(-self.bw, self.bw)), band=self.band)
        vb, fb, _ = gb2.dual_contour(phi_b, level=0.0)
        for i, half in enumerate([12, 10]):
            single = fvdb.Grid.from_points(self._cube_points(vx, half), voxel_size=vx)
            a = (single.ijk.float() * vx).norm(dim=1) - self.R
            g2, phi_s = single.rebuild_narrow_band(a.clamp(-self.bw, self.bw), band=self.band)
            vs, fs, _ = g2.dual_contour(phi_s, level=0.0)
            # vertex order is deterministic (stable surface-cell compaction); positions match
            self.assertEqual(vb[i].jdata.shape[0], vs.shape[0])
            self.assertEqual(fb[i].jdata.shape[0], fs.shape[0])
            self.assertTrue(torch.allclose(vb[i].jdata, vs, atol=1e-4))
            self.assertLess(int(fb[i].jdata.max()), vb[i].jdata.shape[0])  # faces grid-local

    def test_dc_decimation_reduces(self):
        """Decimation reduces the mesh: uniform ``reduce=4`` yields strictly fewer (still valid,
        in-range) vertices than full detail, and curvature-adaptive ``adaptivity=0.5`` yields a
        non-empty mesh with no more vertices than full detail. The decimated paths use double
        atomics, so these are count/validity bounds rather than exact-equality checks."""
        v0, _, _ = self.mesh_grid.dual_contour(self.phi, level=0.0)
        # uniform reduce collapses ~F^2 fewer vertices
        vr, fr, _ = self.mesh_grid.dual_contour(self.phi, level=0.0, reduce=4)
        self.assertGreater(vr.shape[0], 0)
        self.assertLess(vr.shape[0], v0.shape[0])
        self.assertLess(int(fr.max()), vr.shape[0])
        # curvature-adaptive: non-empty, no more verts than full detail
        va, fa, _ = self.mesh_grid.dual_contour(self.phi, level=0.0, adaptivity=0.5)
        self.assertGreater(va.shape[0], 0)
        self.assertLessEqual(va.shape[0], v0.shape[0])
        self.assertLess(int(fa.max()), va.shape[0])

    def test_dc_no_surface_is_empty(self):
        """A field with no sign crossing (all-positive) has no surface cells, so dual_contour returns
        empty but correctly shaped ``(0, 3)`` vertices, faces, and normals rather than erroring."""
        # an all-positive field has no sign crossing -> no surface cells -> empty mesh
        field = torch.full((self.grid.num_voxels,), self.bw, device=self.device)
        v, f, n = self.grid.dual_contour(field, level=0.0)
        self.assertEqual(v.shape[0], 0)
        self.assertEqual(f.shape[0], 0)
        self.assertEqual(tuple(v.shape), (0, 3))
        self.assertEqual(tuple(f.shape), (0, 3))
        self.assertEqual(tuple(n.shape), (0, 3))

    def test_dc_planar_sdf_is_exact(self):
        """A planar (linear) SDF is the one input with an exact analytic output: QEF reproduces a
        plane exactly, so each interior vertex must lie on the plane ``n.x = d + level`` and carry the
        plane normal ``n``, to float precision. The field is the unclamped exact plane SDF (so
        gradients are exact in the interior); vertices near the open mesh boundary are excluded since
        there the central-difference gradient falls back to the centre value (the surface SDF has no
        neighbour outside the finite grid). Covers axis-aligned and tilted planes plus a nonzero level
        (which shifts the plane)."""
        grid = _dense_cube_grid(self.vx, half=12, device=self.device)
        world = grid.ijk.float() * self.vx

        def unit(*components: float) -> torch.Tensor:
            t = torch.tensor(components, device=self.device, dtype=torch.float32)
            return t / t.norm()

        # (plane normal n, offset d, level) -> surface is the plane  n.x = d + level
        for n, d, level in [
            (unit(1.0, 0.0, 0.0), 0.0, 0.0),
            (unit(0.0, 1.0, 0.0), 0.1, 0.0),
            (unit(1.0, 1.0, 1.0), 0.0, 0.0),
            (unit(2.0, -1.0, 0.0), -0.05, 0.05),
        ]:
            phi = world @ n - d  # exact SDF of the plane (|grad| = 1); unclamped -> no band artifacts
            v, _, nrm = grid.dual_contour(phi, level=level)
            interior = v.abs().amax(dim=1) < 0.45  # exclude the open boundary (block spans +/-0.6)
            self.assertGreater(int(interior.sum()), 0)
            v, nrm = v[interior], nrm[interior]
            # each interior vertex lies exactly on the plane n.x = d + level
            self.assertLess(float((v @ n - (d + level)).abs().max()), 1e-4)
            # each interior normal equals the constant plane normal
            self.assertTrue(torch.allclose(nrm, n.expand_as(nrm), atol=1e-4))

    def test_dc_sphere_radius_and_normals_accurate(self):
        """For a sphere SDF the surface is analytically ``|x| = R``: DC must place every vertex within
        a sub-voxel band of that radius, and (the SDF gradient being exactly radial) every normal must
        point along ``x/|x|``."""
        v, _, n = self.mesh_grid.dual_contour(self.phi, level=0.0)
        radius = v.norm(dim=1)
        self.assertLess(float((radius - self.R).abs().max()), 1.0 * self.vx)
        self.assertLess(float((radius - self.R).abs().mean()), 0.25 * self.vx)
        radial = v / radius.clamp_min(1e-9).unsqueeze(1)
        cos = (n * radial).sum(dim=1)  # +1 when the normal is the outward radial direction
        self.assertGreater(float(cos.min()), 0.8)
        self.assertGreater(float(cos.mean()), 0.99)

    def test_dc_anisotropic_normals_are_world_space(self):
        """On anisotropic voxels the index-space SDF gradient points away from the world-space
        normal; DC maps it to world space, so the emitted normals of a world-space sphere SDF stay
        radial and the triangles stay outward-facing (positive signed volume)."""
        voxel_size = torch.tensor([0.04, 0.08, 0.02])
        half = (0.45 / voxel_size).ceil().long().tolist()
        axes = [torch.arange(-h, h + 1, device=self.device) for h in half]
        ijk = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        grid = fvdb.Grid.from_ijk(ijk.int(), voxel_size=voxel_size.tolist())
        phi = (grid.ijk.float() * voxel_size.to(self.device)).norm(dim=1) - self.R
        for kwargs in ({}, {"reduce": 2}, {"adaptivity": 0.5}):
            v, f, n = grid.dual_contour(phi, **kwargs)
            radial = v / v.norm(dim=1, keepdim=True).clamp_min(1e-9)
            cos = (n * radial).sum(dim=1)
            self.assertGreater(float(cos.mean()), 0.98, kwargs)
            self.assertGreater(float(cos.min()), 0.8, kwargs)
            tri = v[f.long()]
            volume = float((tri[:, 0] * torch.linalg.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0
            exact = 4.0 / 3.0 * torch.pi * self.R**3
            self.assertAlmostEqual(volume / exact, 1.0, delta=0.05, msg=str(kwargs))

    def test_dc_adaptive_topology_is_deterministic(self):
        """The adaptive pass sums block normals in fixed point, so which blocks collapse -- and hence
        which triangles are emitted -- are the same on every run. The double-atomic QEF sums may
        differ in the last bits of the vertex positions, and so may flip the winding of a
        near-degenerate triangle, so the triangles are compared as vertex sets."""
        v0, f0, _ = self.mesh_grid.dual_contour(self.phi, level=0.0, adaptivity=0.5)
        for _ in range(3):
            v, f, _ = self.mesh_grid.dual_contour(self.phi, level=0.0, adaptivity=0.5)
            self.assertTrue(torch.equal(f.sort(dim=1).values, f0.sort(dim=1).values))
            self.assertTrue(torch.allclose(v, v0, atol=1e-5))

    def test_dc_sphere_is_valid_closed_genus0(self):
        """A closed sphere mesh is a well-formed genus-0 manifold: non-empty, face indices in range,
        every triangle non-degenerate, one normal per vertex (n.shape == v.shape), no boundary or
        non-manifold edges, and Euler characteristic ``V - E + F == 2`` -- an exact topological
        invariant DC should satisfy for a well-resolved closed SDF. (Normal *direction* is checked in
        test_dc_sphere_radius_and_normals_accurate; this subsumes the generic mesh-validity checks.)"""
        v, f, n = self.mesh_grid.dual_contour(self.phi, level=0.0)
        self.assertGreater(v.shape[0], 0)
        self.assertGreater(f.shape[0], 0)
        self.assertEqual(n.shape, v.shape)
        # face indices in range, no degenerate triangles
        self.assertGreaterEqual(int(f.min()), 0)
        self.assertLess(int(f.max()), v.shape[0])
        self.assertTrue(bool(((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])).all()))
        # closed genus-0 manifold: no boundary / non-manifold edges, Euler characteristic == 2
        num_edges, boundary, nonmanifold = _edge_stats(f, v.shape[0])
        self.assertEqual(boundary, 0)
        self.assertEqual(nonmanifold, 0)
        self.assertEqual(v.shape[0] - num_edges + f.shape[0], 2)

    def _sphere_batch(self, halves, radii, no_surface=(), empty=()):
        """A batch of dense cubes (``half`` voxels each side) carrying a clamped sphere SDF each.
        Grids listed in ``no_surface`` get an all-positive field (no surface cells); grids listed in
        ``empty`` have no voxels at all."""
        points = [
            torch.empty(0, 3, device=self.device) if i in empty else self._cube_points(self.vx, h)
            for i, h in enumerate(halves)
        ]
        gb = fvdb.GridBatch.from_points(fvdb.JaggedTensor(points), voxel_sizes=self.vx)
        fields = []
        for i, r in enumerate(radii):
            f = ((gb.ijk[i].jdata.float() * self.vx).norm(dim=1) - r).clamp(-self.bw, self.bw)
            fields.append(torch.full_like(f, self.bw) if i in no_surface else f)
        return gb, fvdb.JaggedTensor(fields)

    def _assert_batch_matches_single(self, gb, field, exact=True, **kwargs):
        """Mesh the batch at once and each grid on its own, and compare grid by grid. ``exact``
        requires bitwise equality (the non-decimated path is deterministic); otherwise the vertex and
        face counts and the faces' vertex sets must match and the positions agree to float tolerance
        (decimation accumulates cluster QEFs with double atomics, whose summation order varies, and
        can flip the winding of a near-degenerate triangle)."""
        vb, fb, nb = fvdb.functional.dual_contour_batch(gb, field, **kwargs)
        for i in range(gb.grid_count):
            single = gb[i]
            vs, fs, ns = fvdb.functional.dual_contour_batch(single, field[i], **kwargs)
            v, f, n = vb[i].jdata, fb[i].jdata, nb[i].jdata
            self.assertEqual(v.shape, vs.jdata.shape, f"grid {i} vertex count")
            self.assertEqual(f.shape, fs.jdata.shape, f"grid {i} face count")
            if f.shape[0] > 0:
                self.assertGreaterEqual(int(f.min()), 0)
                self.assertLess(int(f.max()), v.shape[0])  # faces are grid-local
            if exact:
                self.assertTrue(torch.equal(v, vs.jdata), f"grid {i} vertices")
                self.assertTrue(torch.equal(f, fs.jdata), f"grid {i} faces")
                self.assertTrue(torch.equal(n, ns.jdata), f"grid {i} normals")
            else:
                self.assertTrue(torch.allclose(v, vs.jdata, atol=1e-5), f"grid {i} vertices")
                self.assertTrue(torch.equal(f.sort(dim=1).values, fs.jdata.sort(dim=1).values), f"grid {i} faces")

    def test_dc_batch_is_bitwise_per_grid(self):
        """The whole batch is meshed in one pass, but each grid's slice must be bitwise identical to
        meshing that grid alone -- across grids of different sizes, a grid with no surface, and an
        empty (zero-voxel) grid, which must come back as empty meshes without shifting the others."""
        gb, field = self._sphere_batch([12, 6, 10, 8, 9], [0.3, 0.15, 0.3, 0.2, 0.25], no_surface=(1,), empty=(3,))
        self._assert_batch_matches_single(gb, field)
        v, f, n = fvdb.functional.dual_contour_batch(gb, field)
        for i in (1, 3):
            self.assertEqual(v[i].jdata.shape[0], 0)
            self.assertEqual(f[i].jdata.shape[0], 0)
            self.assertEqual(n[i].jdata.shape[0], 0)

    def test_dc_batch_decimation_does_not_merge_grids(self):
        """Decimation clusters are keyed per grid, so overlapping grids in one batch never share a
        cluster: a batch of identical grids must decimate each grid exactly as it would alone (same
        vertex and face counts, same faces, positions to atomic-summation tolerance)."""
        gb, field = self._sphere_batch([10, 10, 10], [0.3, 0.3, 0.3])
        for kwargs in ({"reduce": 4}, {"adaptivity": 0.5}, {"reduce": 2, "adaptivity": 0.3}):
            self._assert_batch_matches_single(gb, field, exact=False, **kwargs)

    def test_dc_batch_of_many_small_grids(self):
        """A batch of many small grids (the generative-model decode case the batched pipeline is
        for) matches meshing each grid alone."""
        halves = [5 + (i % 4) for i in range(24)]
        radii = [0.08 + 0.01 * (i % 7) for i in range(24)]
        gb, field = self._sphere_batch(halves, radii)
        self._assert_batch_matches_single(gb, field)

    def test_dc_batch_spans_multiple_chunks(self):
        """Consecutive grids are meshed in chunks holding at most _DC_MAX_CHUNK_VOXELS voxels (a
        single larger grid forms its own chunk); a batch of three 129^3 grids (~2.1M voxels each)
        needs one chunk per grid and must still match per-grid meshing."""
        gb, field = self._sphere_batch([64, 64, 64], [2.0, 2.5, 3.0])
        # no two of the grids fit in one chunk
        self.assertGreater(gb.num_voxels_at(0) + gb.num_voxels_at(1), _DC_MAX_CHUNK_VOXELS)
        self._assert_batch_matches_single(gb, field)

    def test_dc_sliced_batch_view(self):
        """A sliced GridBatch view starts at a nonzero voxel offset in the shared storage; meshing it
        must match meshing the grids alone."""
        gb, field = self._sphere_batch([8, 12, 6, 10], [0.2, 0.3, 0.15, 0.3])
        view = gb[1:]
        self._assert_batch_matches_single(view, field[1:])

    def test_dc_rejects_invalid_scalars(self):
        """Out-of-range or non-finite scalar arguments raise instead of being silently clamped or
        ignored: reduce < 1, adaptivity outside [0, 1.5] (or NaN), and a non-finite level."""
        for kwargs, pattern in [
            ({"reduce": 0}, "reduce"),
            ({"reduce": -3}, "reduce"),
            ({"adaptivity": -0.1}, "adaptivity"),
            ({"adaptivity": 1.6}, "adaptivity"),
            ({"adaptivity": float("nan")}, "adaptivity"),
            ({"level": float("nan")}, "level"),
            ({"level": float("inf")}, "level"),
            ({"level": 1e39}, "level"),  # finite as a double, inf as the float32 the kernels compare in
        ]:
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, pattern):
                self.mesh_grid.dual_contour(self.phi, **kwargs)
        # the range endpoints are accepted
        self.mesh_grid.dual_contour(self.phi, adaptivity=1.5)
        self.mesh_grid.dual_contour(self.phi, adaptivity=0.0, reduce=1)

    def test_dc_rejects_non_finite_field(self):
        """A NaN or inf in the field raises (it would otherwise silently classify as outside), as does
        a finite float64 value beyond the float32 range the kernels read (it would become inf)."""
        for bad, dtype in ((float("nan"), torch.float32), (float("inf"), torch.float32), (1e300, torch.float64)):
            phi = self.phi.to(dtype, copy=True)
            phi[0] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                self.mesh_grid.dual_contour(phi)
        self.mesh_grid.dual_contour(self.phi.double())  # an in-range float64 field is accepted

    def test_max_chunk_voxels_mirrors_cpp(self):
        """_DC_MAX_CHUNK_VOXELS must equal kMaxChunkVoxels in DualContour.cu, or the multi-chunk test
        silently stops spanning several chunks. Needs the source tree (skipped without it)."""
        src = Path(__file__).resolve().parents[2] / "src" / "fvdb" / "detail" / "ops" / "DualContour.cu"
        if not src.is_file():
            self.skipTest(f"source file not found: {src}")
        match = re.search(r"kMaxChunkVoxels\s*=\s*int64_t\(1\)\s*<<\s*(\d+);", src.read_text())
        self.assertIsNotNone(match, "kMaxChunkVoxels definition not found")
        assert match is not None
        self.assertEqual(1 << int(match.group(1)), _DC_MAX_CHUNK_VOXELS)

    def test_dc_rejects_multi_column_field(self):
        """A field whose jdata has more than one column raises, even when its total element count
        equals the voxel count (it would otherwise be flattened and paired with the wrong voxels)."""
        rng = torch.arange(4, device=self.device)
        ijk = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), dim=-1).reshape(-1, 3)
        grid = fvdb.Grid.from_ijk(ijk.int(), voxel_size=self.vx)
        n = grid.num_voxels  # 64: even, so an (n/2, 2) field has exactly n elements
        with self.assertRaisesRegex(ValueError, "scalar field"):
            grid.dual_contour(torch.zeros(n // 2, 2, device=self.device))
        grid.dual_contour(torch.zeros(n, 1, device=self.device))  # (N, 1) is accepted

    def test_dc_rejects_mismatched_field_offsets(self):
        """A batch field with the right total and list count but a different per-grid split raises
        (it would otherwise be meshed against the wrong grid's voxels)."""
        gb, field = self._sphere_batch([12, 10], [0.3, 0.3])
        n0 = gb.num_voxels_at(0)
        n1 = gb.num_voxels_at(1)
        self.assertNotEqual(n0, n1)
        data = field.jdata
        swapped = fvdb.JaggedTensor([data[:n1], data[n1:]])
        self.assertEqual(swapped.jdata.shape[0], n0 + n1)
        with self.assertRaisesRegex(ValueError, "offsets"):
            fvdb.functional.dual_contour_batch(gb, swapped)

    def test_dc_decimation_rejects_overflowing_key_range(self):
        """Decimation packs per-grid cluster keys into int64 over the grid's surface-cell bounding
        box; a surface spanning ~2M voxels per axis would overflow them, so decimating it raises
        rather than silently merging distant cells. Meshing it without decimation still works."""
        rng = torch.arange(-6, 7, device=self.device)
        cube = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), dim=-1).reshape(-1, 3)
        far = 2_000_000
        grid = fvdb.Grid.from_ijk(torch.cat([cube, cube + far]).int(), voxel_size=1.0)
        ijk = grid.ijk.float()
        centre = torch.where((ijk > far / 2).all(dim=1, keepdim=True), float(far), 0.0)
        phi = ((ijk - centre).norm(dim=1) - 4.0).clamp(-3.0, 3.0)
        v, f, _ = grid.dual_contour(phi)
        self.assertGreater(v.shape[0], 0)
        self.assertGreater(f.shape[0], 0)
        with self.assertRaisesRegex(ValueError, "decimation"):
            grid.dual_contour(phi, reduce=2)

    def _cube_points(self, vx: float, half: int) -> torch.Tensor:
        rng = torch.arange(-half, half + 1, device=self.device, dtype=torch.float32)
        ii, jj, kk = torch.meshgrid(rng, rng, rng, indexing="ij")
        return torch.stack([ii, jj, kk], dim=-1).reshape(-1, 3) * vx


if __name__ == "__main__":
    unittest.main()
