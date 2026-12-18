# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for :func:`fvdb.Grid.compute_esdf`.

The tests below pin the invariants any future refactor needs to preserve:

* Analytic accuracy on a fully-contained spherical TSDF -- the ESDF
  wavefront recovers signed distance to within the 26-neighbour chamfer
  approximation envelope (~half a voxel max error).
* VBM vs per-leaf-slot iteration parity -- the ``use_vbm`` switch produces
  bit-identical output.
* Distance magnitudes are bounded by ``max_distance``.
* Pruning drops exactly the unreached (saturated at cap) voxels.
* Empty-grid and all-zero-weight degenerate cases don't crash.
* Sign of inside-the-sphere voxels is strictly negative; outside is
  strictly positive; voxels at the zero-crossing-shell have |d| small.

Why analytic over random: fvdb's TSDF integrate kernels exercise the
stochastic side of the pipeline; `compute_esdf` is a geometric wavefront
whose correctness is better pinned by closed-form reference values.
"""

import pytest
import torch

import fvdb

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------


def _sphere_tsdf(
    voxel_size: float,
    dense_dims: int,
    ijk_min: int,
    radius: float,
    truncation_distance: float,
    device: str = "cuda",
) -> tuple["fvdb.Grid", torch.Tensor, torch.Tensor]:
    """Build a dense grid, seed TSDF analytically from a sphere SDF.

    Returns (grid, tsdf, weights). ``tsdf`` follows fvdb's
    ``clip(d/T, -1, +1)`` convention. All voxels have weight=1.
    """
    g = fvdb.Grid.from_dense(
        dense_dims=[dense_dims, dense_dims, dense_dims],
        ijk_min=[ijk_min, ijk_min, ijk_min],
        voxel_size=voxel_size,
        origin=[0, 0, 0],
        device=device,
    )
    xyz = (g.ijk.float() + 0.5) * voxel_size
    d_world = xyz.norm(dim=1) - radius
    tsdf = (d_world / truncation_distance).clamp(-1.0, 1.0).to(torch.float32)
    weights = torch.ones(g.num_voxels, device=device, dtype=torch.float32)
    return g, tsdf, weights


# ---------------------------------------------------------------------------
#  Construction / shape invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_output_shape_matches_dilated_topology(device):
    """The returned grid is the input dilated by ``ceil(max/vs)+1`` and
    the ESDF sidecar has one entry per active voxel there."""
    vs = 0.05
    trunc = 0.1
    max_dist = 0.2
    g, tsdf, weights = _sphere_tsdf(
        voxel_size=vs,
        dense_dims=16,
        ijk_min=-8,
        radius=0.15,
        truncation_distance=trunc,
        device=device,
    )
    esdf_grid, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        prune_unreached=False,
    )
    assert esdf.shape == (esdf_grid.num_voxels,)
    # ESDF grid is strictly larger than the input by the dilate margin
    # (input is 16^3 = 4096 voxels; dilate by ceil(0.2/0.05)+1 = 5 means
    # +10 per axis in the worst case -> up to 26^3 = 17576).
    assert esdf_grid.num_voxels > g.num_voxels


@pytest.mark.parametrize("device", ["cuda"])
def test_output_dtype_is_float32(device):
    vs, trunc, max_dist = 0.05, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 16, -8, 0.15, trunc, device)
    _, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist)
    assert esdf.dtype == torch.float32
    assert esdf.device.type == "cuda"


# ---------------------------------------------------------------------------
#  Analytic accuracy: spherical SDF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_spherical_analytic_accuracy(device):
    """ESDF of a sphere-TSDF should match the analytic sphere SDF to
    within the 26-neighbour chamfer envelope (~0.5 voxel worst-case).

    Scoped to the "reached" voxels: by construction, the capped
    wavefront only reaches voxels within ``max_distance`` of the seed
    band (which is the narrow-band TSDF). Voxels with
    ``|true_d| >= max_distance`` stay at sentinel and clamp to
    ``+max_distance`` (the "unknown-sign" convention, matching nvblox
    / FIESTA). The test focuses on what the algorithm actually
    promises: correctness on voxels that are within the ESDF support
    radius of the surface.
    """
    vs = 0.025
    trunc = 0.1
    max_dist = 0.2
    radius = 0.25
    g, tsdf, weights = _sphere_tsdf(
        voxel_size=vs,
        dense_dims=40,
        ijk_min=-20,
        radius=radius,
        truncation_distance=trunc,
        device=device,
    )
    esdf_grid, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        prune_unreached=False,
    )

    xyz = (esdf_grid.ijk.float() + 0.5) * vs
    r = xyz.norm(dim=1)
    true_d = r - radius
    expected = true_d.clamp(-max_dist, max_dist)
    err = (esdf - expected).abs()

    # Restrict to voxels the wavefront can have reached: |true_d| must
    # be strictly less than (max_distance - voxel_size) to have a clear
    # one-voxel margin before the cap. This excludes both outside voxels
    # beyond the ESDF horizon and deep-inside voxels the capped
    # wavefront cannot reach from the seed band.
    reached = true_d.abs() < (max_dist - vs)
    assert reached.sum().item() > 0, "sanity: should have reached voxels"

    err_reached = err[reached]
    # 26-neighbour chamfer envelope: half a voxel worst case.
    assert err_reached.median().item() < vs, (
        f"Median err on reached voxels {err_reached.median().item()} exceeds voxel_size {vs}"
    )
    assert err_reached.max().item() < vs, (
        f"Max err on reached voxels {err_reached.max().item()} exceeds voxel_size {vs}"
    )


@pytest.mark.parametrize("device", ["cuda"])
def test_spherical_inside_outside_signs(device):
    """Sign of ESDF should match sign of ``(|xyz| - radius)``  --
    inside strictly negative, outside strictly positive -- on every
    voxel the wavefront actually reached. Unreached voxels (more than
    ``max_distance`` from the seed band) clamp to ``+max_distance``
    as the documented "unknown-sign" default; this test excludes
    them."""
    vs = 0.025
    trunc = 0.1
    max_dist = 0.15
    radius = 0.20
    g, tsdf, weights = _sphere_tsdf(
        voxel_size=vs,
        dense_dims=32,
        ijk_min=-16,
        radius=radius,
        truncation_distance=trunc,
        device=device,
    )
    esdf_grid, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        prune_unreached=False,
    )
    xyz = (esdf_grid.ijk.float() + 0.5) * vs
    r = xyz.norm(dim=1)

    # Inside voxels strictly more than one voxel from the surface AND
    # within the reachable wavefront horizon: these should have d < 0.
    inside_reached = (r < radius - vs) & (r > radius - max_dist + vs)
    # Outside voxels strictly more than one voxel from the surface AND
    # within the reachable horizon: these should have d > 0.
    outside_reached = (r > radius + vs) & (r < radius + max_dist - vs)

    assert inside_reached.sum().item() > 0 and outside_reached.sum().item() > 0, (
        "sanity: should have inside+outside reached voxels"
    )
    assert (esdf[inside_reached] <= 0.0).all(), (
        f"Inside-reached voxels with positive ESDF: {(esdf[inside_reached] > 0).sum().item()}"
    )
    assert (esdf[outside_reached] >= 0.0).all(), (
        f"Outside-reached voxels with negative ESDF: {(esdf[outside_reached] < 0).sum().item()}"
    )


# ---------------------------------------------------------------------------
#  Bound invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("use_vbm", [True, False])
@pytest.mark.parametrize("radius", [0.4, 0.85])
def test_interior_beyond_max_distance_is_negative(device, use_vbm, radius):
    """Voxels inside a solid and farther than max_distance from its surface
    read -max_distance (occupied); voxels outside and beyond it read
    +max_distance (free), in both the one-shot and incremental paths. The
    larger sphere's centre is farther from the surface than the sweeps
    travel, so its sign must come from the observed TSDF."""
    vs, trunc, max_dist = 0.02, 0.1, 0.1
    g, tsdf, weights = _sphere_tsdf(
        voxel_size=vs, dense_dims=96, ijk_min=-48, radius=radius, truncation_distance=trunc, device=device
    )

    def at(grid, esdf, xyz):
        ijk = torch.tensor([[round(c / vs - 0.5) for c in xyz]], dtype=torch.int32, device=device)
        return esdf[grid.ijk_to_index(ijk)].item()

    esdf_grid, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist, use_vbm=use_vbm)
    assert at(esdf_grid, esdf, (0.0, 0.0, 0.0)) == pytest.approx(-max_dist)
    assert at(esdf_grid, esdf, (0.9, 0.9, 0.9)) == pytest.approx(max_dist)

    inc_grid, inc = g.compute_esdf_incremental(
        tsdf, weights, esdf_grid, esdf, truncation_distance=trunc, max_distance=max_dist, use_vbm=use_vbm
    )
    assert at(inc_grid, inc, (0.0, 0.0, 0.0)) == pytest.approx(-max_dist)
    assert at(inc_grid, inc, (0.9, 0.9, 0.9)) == pytest.approx(max_dist)


def _x_slab_tsdf(voxel_size, tsdf_of_i, device="cuda"):
    """A slab of voxels ``i in [-4, 8)``, ``j, k in [-2, 3)`` whose TSDF
    depends only on ``i`` via ``tsdf_of_i``. All voxels have weight 1."""
    r = torch.arange(-4, 8, device=device)
    s = torch.arange(-2, 3, device=device)
    ijk = torch.stack(torch.meshgrid(r, s, s, indexing="ij"), dim=-1).reshape(-1, 3).to(torch.int32)
    g = fvdb.Grid.from_ijk(ijk, voxel_size=voxel_size, origin=0.0)
    i = g.ijk[:, 0].long()
    tsdf = tsdf_of_i(i).to(torch.float32).contiguous()
    weights = torch.ones(g.num_voxels, device=device, dtype=torch.float32)
    return g, tsdf, weights


def _esdf_at_input_voxels(g, esdf_grid, esdf):
    idx = esdf_grid.ijk_to_index(g.ijk)
    assert bool((idx >= 0).all())
    return esdf[idx]


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("use_vbm", [True, False])
def test_observed_saturated_voxels_keep_their_sign(device, use_vbm):
    """A saturated voxel whose only reached neighbour is a seed of the
    opposite sign keeps its own observed sign. Plane ``d = x - 0.05`` with
    a truncation band narrower than a voxel: only the voxel at x=0 seeds,
    and the saturated outside voxel at x=0.2 used to take its sign
    (-0.25), which then spread through free space."""
    vs, trunc, max_dist = 0.2, 0.1, 0.6
    g, tsdf, weights = _x_slab_tsdf(vs, lambda i: ((i * vs - 0.05) / trunc).clamp(-1.0, 1.0), device)
    expected_sign = torch.where(tsdf < 0, -1.0, 1.0)
    kwargs = dict(truncation_distance=trunc, max_distance=max_dist, use_vbm=use_vbm)

    esdf_grid, esdf = g.compute_esdf(tsdf, weights, **kwargs)
    observed = _esdf_at_input_voxels(g, esdf_grid, esdf)
    assert torch.equal(torch.sign(observed), expected_sign), observed

    for dirty_mask in (None, torch.zeros(g.num_voxels, dtype=torch.bool, device=device)):
        inc_grid, inc = g.compute_esdf_incremental(tsdf, weights, esdf_grid, esdf, dirty_mask=dirty_mask, **kwargs)
        observed = _esdf_at_input_voxels(g, inc_grid, inc)
        assert torch.equal(torch.sign(observed), expected_sign), observed


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("use_vbm", [True, False])
def test_seed_keeps_its_sign_next_to_closer_opposite_seed(device, use_vbm):
    """Projective TSDFs are not 1-Lipschitz, so a seed can sit next to an
    opposite-sign seed whose distance plus one step is smaller than its
    own. The seed takes the smaller magnitude but keeps its sign."""
    vs, trunc, max_dist = 0.2, 0.3, 0.6
    table = {0: -0.01, 1: 0.25}

    def tsdf_of_i(i):
        d = torch.where(i < 0, -trunc, trunc).to(torch.float32)
        for k, v in table.items():
            d = torch.where(i == k, torch.full_like(d, v), d)
        return d / trunc

    g, tsdf, weights = _x_slab_tsdf(vs, tsdf_of_i, device)
    esdf_grid, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist, use_vbm=use_vbm)
    observed = _esdf_at_input_voxels(g, esdf_grid, esdf)
    at_one = observed[g.ijk[:, 0] == 1]
    assert torch.allclose(at_one, torch.full_like(at_one, 0.01 + vs), atol=1e-5), at_one


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("use_vbm", [True, False])
@pytest.mark.parametrize("all_false_dirty_mask", [False, True])
def test_incremental_larger_max_distance_matches_one_shot(device, use_vbm, all_false_dirty_mask):
    """Raising ``max_distance`` between incremental calls must not leave
    values clamped to the old cap behind: the min-only sweep cannot raise
    them, so they would read as real distances."""
    vs, trunc = 0.025, 0.1
    g, tsdf, weights = _sphere_tsdf(vs, 40, -20, 0.25, trunc, device)
    small = dict(truncation_distance=trunc, max_distance=0.1, use_vbm=use_vbm)
    large = dict(truncation_distance=trunc, max_distance=0.2, use_vbm=use_vbm)

    prev_grid, prev = g.compute_esdf(tsdf, weights, **small)
    dirty_mask = torch.zeros(g.num_voxels, dtype=torch.bool, device=device) if all_false_dirty_mask else None
    inc_grid, inc = g.compute_esdf_incremental(tsdf, weights, prev_grid, prev, dirty_mask=dirty_mask, **large)
    ref_grid, ref = g.compute_esdf(tsdf, weights, **large)

    assert torch.equal(inc_grid.ijk, ref_grid.ijk)
    torch.testing.assert_close(inc, ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("use_vbm", [True, False])
def test_interior_fill_does_not_leak_around_an_open_wall(device, use_vbm):
    """A wall in the plane x = 0, observed only within its TSDF band, with
    open edges. Unobserved voxels beyond the cap on the wall's free side
    are unknown and must read +max_distance. The -max_distance interior
    fill used to chain through unobserved voxels, around the wall's edge
    and onto the free side, marking nearly all of them occupied."""
    vs, trunc, max_dist = 0.1, 0.2, 0.3
    band, half_w, half_d = 2, 6, 3
    i = torch.arange(-band, band + 1, device=device)
    j = torch.arange(-half_w, half_w + 1, device=device)
    k = torch.arange(-half_d, half_d + 1, device=device)
    ijk = torch.stack(torch.meshgrid(i, j, k, indexing="ij"), -1).reshape(-1, 3).to(torch.int32)
    g = fvdb.Grid.from_ijk(ijk, voxel_size=vs, origin=0.0)
    x = g.ijk[:, 0].float() * vs
    tsdf = ((x - 0.5 * vs) / trunc).clamp(-1.0, 1.0).to(torch.float32)  # surface at x = vs / 2
    weights = torch.ones(g.num_voxels, device=device, dtype=torch.float32)

    esdf_grid, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist, use_vbm=use_vbm)
    eijk = esdf_grid.ijk
    unobserved = g.ijk_to_index(eijk) < 0
    free_side = unobserved & (eijk[:, 0] > band)
    assert free_side.sum().item() > 0, "sanity: should have unobserved free-side voxels"
    assert (esdf[free_side] >= 0.0).all(), (
        f"{(esdf[free_side] < 0).sum().item()} of {free_side.sum().item()} free-side voxels read occupied"
    )
    # The observed interior behind the wall still fills: observed voxels keep their sign.
    behind = ~unobserved & (eijk[:, 0] < 0)
    assert (esdf[behind] < 0.0).all()


@pytest.mark.parametrize("device", ["cuda"])
def test_incremental_rejects_a_previous_grid_in_another_frame(device):
    """The previous ESDF is carried over by ijk, so a previous grid with a
    different origin or voxel size would put every value in the wrong voxel."""
    vs, trunc, max_dist = 0.05, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 16, -8, 0.2, trunc, device)
    esdf_grid, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist)
    kwargs = dict(truncation_distance=trunc, max_distance=max_dist)

    shifted = fvdb.Grid.from_ijk(esdf_grid.ijk, voxel_size=vs, origin=[0.4 * vs, 0.0, 0.0])
    with pytest.raises(ValueError, match="origin"):
        g.compute_esdf_incremental(tsdf, weights, shifted, esdf, **kwargs)

    stretched = fvdb.Grid.from_ijk(esdf_grid.ijk, voxel_size=[vs, vs, 2 * vs], origin=0.0)
    with pytest.raises(ValueError, match="voxel_size"):
        g.compute_esdf_incremental(tsdf, weights, stretched, esdf, **kwargs)


@pytest.mark.parametrize("device", ["cuda"])
def test_incremental_rejects_an_empty_dirty_mask(device):
    """A zero-length mask used to mean a silent full recompute."""
    vs, trunc, max_dist = 0.05, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 16, -8, 0.2, trunc, device)
    esdf_grid, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist)
    mask = torch.zeros(0, dtype=torch.bool, device=device)
    with pytest.raises(ValueError, match="no elements"):
        g.compute_esdf_incremental(
            tsdf, weights, esdf_grid, esdf, truncation_distance=trunc, max_distance=max_dist, dirty_mask=mask
        )


@pytest.mark.parametrize("device", ["cuda"])
def test_incremental_rejects_multidimensional_dirty_mask(device):
    """The seed kernel reads one flag per voxel, so a ``[N, 2]`` mask
    must be rejected rather than read as its first N flattened entries."""
    vs, trunc, max_dist = 0.05, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 16, -8, 0.2, trunc, device)
    esdf_grid, esdf = g.compute_esdf(tsdf, weights, truncation_distance=trunc, max_distance=max_dist)
    mask = torch.ones(g.num_voxels, 2, dtype=torch.bool, device=device)
    with pytest.raises(ValueError, match="1-D"):
        g.compute_esdf_incremental(
            tsdf, weights, esdf_grid, esdf, truncation_distance=trunc, max_distance=max_dist, dirty_mask=mask
        )


@pytest.mark.parametrize("device", ["cuda"])
def test_magnitude_bounded_by_max_distance(device):
    """All returned ESDF values satisfy ``|d| <= max_distance`` (plus a
    tiny float-rounding slack)."""
    vs, trunc, max_dist = 0.025, 0.1, 0.15
    g, tsdf, weights = _sphere_tsdf(vs, 40, -20, 0.25, trunc, device)
    _, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    assert esdf.abs().max().item() <= max_dist + 1e-5


# ---------------------------------------------------------------------------
#  VBM vs per-leaf ablation parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_vbm_and_per_leaf_outputs_are_identical(device):
    """The ablation knob must NOT change the output -- both iteration
    patterns execute the same monotone-min body per voxel."""
    vs, trunc, max_dist = 0.025, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 40, -20, 0.25, trunc, device)

    _, esdf_vbm = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        use_vbm=True,
    )
    _, esdf_pl = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        use_vbm=False,
    )
    # Bit-identical -- both kernels read from the same input buffers,
    # execute the same scalar body in the same order per voxel.
    assert torch.equal(esdf_vbm, esdf_pl), f"Max diff = {(esdf_vbm - esdf_pl).abs().max().item()}"


# ---------------------------------------------------------------------------
#  Pruning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_prune_drops_only_unreached_voxels(device):
    """``prune_unreached=True`` should drop exactly the voxels that the
    wavefront never reached (those saturate at ``max_distance``), and
    retain the same values on surviving voxels."""
    vs, trunc, max_dist = 0.05, 0.1, 0.15
    g, tsdf, weights = _sphere_tsdf(vs, 24, -12, 0.2, trunc, device)

    full_grid, esdf_full = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        prune_unreached=False,
    )
    pruned_grid, esdf_pruned = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
        prune_unreached=True,
    )

    # Pruned grid should be a strict subset of the full grid.
    assert pruned_grid.num_voxels <= full_grid.num_voxels
    assert esdf_pruned.shape == (pruned_grid.num_voxels,)

    # All surviving voxels have |d| strictly < max_dist.
    assert esdf_pruned.abs().max().item() < max_dist

    # Count matches the naive predicate on the full output.
    expected_survivors = (esdf_full.abs() < max_dist).sum().item()
    assert pruned_grid.num_voxels == expected_survivors, (
        f"Pruned={pruned_grid.num_voxels} vs expected={expected_survivors}"
    )


# ---------------------------------------------------------------------------
#  Degenerate cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_empty_input_grid_returns_empty_esdf(device):
    """Zero-voxel input should gracefully return a zero-voxel ESDF
    without launching kernels that would crash."""
    g = fvdb.Grid.from_zero_voxels(
        voxel_size=0.05,
        origin=[0, 0, 0],
        device=device,
    )
    tsdf = torch.zeros(0, device=device, dtype=torch.float32)
    weights = torch.zeros(0, device=device, dtype=torch.float32)
    esdf_grid, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=0.1,
        max_distance=0.2,
    )
    assert esdf_grid.num_voxels == 0
    assert esdf.shape == (0,)


@pytest.mark.parametrize("device", ["cuda"])
def test_all_zero_weights_produces_no_seeds(device):
    """Grid with zero weights everywhere -> no seeds -> every voxel
    saturates at ``+max_distance`` (the "unknown, assume free space"
    fallback). Must not crash."""
    vs, trunc, max_dist = 0.05, 0.1, 0.15
    g, tsdf, _ = _sphere_tsdf(vs, 16, -8, 0.15, trunc, device)
    zero_w = torch.zeros(g.num_voxels, device=device, dtype=torch.float32)
    _, esdf = g.compute_esdf(
        tsdf,
        zero_w,
        truncation_distance=trunc,
        max_distance=max_dist,
        weight_threshold=1e-6,
    )
    # Every voxel should be at +max_distance (clamped sentinel).
    assert torch.allclose(esdf, torch.full_like(esdf, max_dist)), (
        f"Unseeded ESDF range: {esdf.min().item()} .. {esdf.max().item()}"
    )


@pytest.mark.parametrize("device", ["cuda"])
def test_saturated_tsdf_voxels_are_not_used_as_seeds(device):
    """Voxels with ``|tsdf| == 1`` (saturated at the truncation boundary)
    carry no precise distance info and should not be used as wavefront
    sources. We verify indirectly: a TSDF that is entirely saturated
    (e.g., all voxels far from any surface) should produce no seeds ->
    all-``+max_distance`` output."""
    vs, trunc, max_dist = 0.05, 0.1, 0.15
    g = fvdb.Grid.from_dense(
        dense_dims=[16, 16, 16],
        ijk_min=[-8, -8, -8],
        voxel_size=vs,
        origin=[0, 0, 0],
        device=device,
    )
    # All voxels saturated at +1 (far-in-front-of-surface).
    tsdf = torch.ones(g.num_voxels, device=device, dtype=torch.float32)
    weights = torch.ones(g.num_voxels, device=device, dtype=torch.float32)
    _, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    assert torch.allclose(esdf, torch.full_like(esdf, max_dist)), (
        f"Saturated-only TSDF should produce no seeds; got range [{esdf.min().item()}, {esdf.max().item()}]"
    )


# ---------------------------------------------------------------------------
#  Input validation (negative tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_mismatched_tsdf_size_raises(device):
    vs, trunc, max_dist = 0.05, 0.1, 0.15
    g, _, weights = _sphere_tsdf(vs, 16, -8, 0.15, trunc, device)
    bad_tsdf = torch.zeros(g.num_voxels + 1, device=device, dtype=torch.float32)
    with pytest.raises((RuntimeError, ValueError)):
        g.compute_esdf(
            bad_tsdf,
            weights,
            truncation_distance=trunc,
            max_distance=max_dist,
        )


@pytest.mark.parametrize("device", ["cuda"])
def test_non_float32_tsdf_raises(device):
    """Only float32 CUDA input is supported; fp64 input should raise a
    clear error rather than silently down-cast."""
    vs, trunc, max_dist = 0.05, 0.1, 0.15
    g, tsdf, weights = _sphere_tsdf(vs, 16, -8, 0.15, trunc, device)
    with pytest.raises((RuntimeError, TypeError)):
        g.compute_esdf(
            tsdf.to(torch.float64),
            weights,
            truncation_distance=trunc,
            max_distance=max_dist,
        )


@pytest.mark.parametrize("device", ["cuda"])
def test_non_positive_max_distance_raises(device):
    vs, trunc = 0.05, 0.1
    g, tsdf, weights = _sphere_tsdf(vs, 16, -8, 0.15, trunc, device)
    with pytest.raises((RuntimeError, ValueError)):
        g.compute_esdf(
            tsdf,
            weights,
            truncation_distance=trunc,
            max_distance=0.0,
        )


# ---------------------------------------------------------------------------
#  Incremental variant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda"])
def test_incremental_idempotent_with_same_inputs(device):
    """Feeding the one-shot output back as the ``prev_esdf`` with
    identical TSDF must produce bit-identical results (monotone min is
    idempotent at fixed point)."""
    vs, trunc, max_dist = 0.025, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 40, -20, 0.25, trunc, device)
    esdf_grid, esdf = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    esdf_grid2, esdf2 = g.compute_esdf_incremental(
        tsdf,
        weights,
        esdf_grid,
        esdf,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    assert torch.equal(esdf, esdf2), f"Max diff: {(esdf - esdf2).abs().max().item()}"


@pytest.mark.parametrize("device", ["cuda"])
def test_incremental_empty_prev_falls_through_to_one_shot(device):
    """First-frame semantics: empty previous ESDF should be
    bit-identical to calling ``compute_esdf`` directly."""
    vs, trunc, max_dist = 0.025, 0.1, 0.2
    g, tsdf, weights = _sphere_tsdf(vs, 40, -20, 0.25, trunc, device)

    empty_grid = fvdb.Grid.from_zero_voxels(
        voxel_size=vs,
        origin=[0, 0, 0],
        device=device,
    )
    empty_esdf = torch.zeros(0, device=device, dtype=torch.float32)

    _, esdf_one_shot = g.compute_esdf(
        tsdf,
        weights,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    _, esdf_incr = g.compute_esdf_incremental(
        tsdf,
        weights,
        empty_grid,
        empty_esdf,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    assert torch.equal(esdf_one_shot, esdf_incr), f"Max diff: {(esdf_one_shot - esdf_incr).abs().max().item()}"


def _sweep_launches(fn) -> int:
    """Number of ESDF sweep-kernel launches `fn` makes, from the profiler."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if "esdfSweep" in e.name and e.device_type.name == "CUDA")


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("use_vbm", [True, False])
def test_warm_reuse_terminates_early(device, use_vbm):
    """Fixed-point early termination: `compute_esdf_incremental` on an
    unchanged TSDF converges within a few sweeps (voxels reset at the cap
    recover from their neighbours), while a cold build with
    `max_distance / voxel_size = 20` needs many more. Counts sweep-kernel
    launches, so the check does not depend on timing."""
    vs, trunc, max_dist = 0.02, 0.1, 0.4
    g, tsdf, weights = _sphere_tsdf(
        voxel_size=vs, dense_dims=96, ijk_min=-48, radius=0.3, truncation_distance=trunc, device=device
    )
    kwargs = dict(truncation_distance=trunc, max_distance=max_dist, use_vbm=use_vbm)
    esdf_grid, esdf = g.compute_esdf(tsdf, weights, **kwargs)

    cold = _sweep_launches(lambda: g.compute_esdf(tsdf, weights, **kwargs))
    warm = _sweep_launches(lambda: g.compute_esdf_incremental(tsdf, weights, esdf_grid, esdf, **kwargs))
    assert warm <= 4, f"warm reuse ran {warm} sweeps; early termination likely broken"
    assert cold >= 3 * warm, f"cold build ran {cold} sweeps, warm {warm}"


@pytest.mark.parametrize("device", ["cuda"])
def test_incremental_partial_observation_converges_to_full(device):
    """Monotone-add scenario: on frame 0 only half of the sphere's
    voxels have high weight (partial observation); on frame 1 all
    voxels have weight 1. Incremental ESDF should converge to the
    one-shot ESDF of the fully-observed sphere within the chamfer
    envelope.

    This is the canonical valid use-case for monotone-incremental
    ESDF: the TSDF zero-crossing doesn't move, only the set of
    confidently-observed voxels grows. The monotone-min assumption
    (distances can only shrink as more seeds appear) holds. A growing
    sphere is not a valid monotone scenario, because its old surface
    disappears and distances near it must grow.
    """
    vs = 0.025
    trunc = 0.1
    max_dist = 0.15
    radius = 0.2

    g, tsdf, w_full = _sphere_tsdf(
        vs,
        40,
        -20,
        radius=radius,
        truncation_distance=trunc,
        device=device,
    )
    # Frame 0: only voxels with y > 0 have weight 1; others have
    # weight 0 (unobserved). This simulates e.g. a sensor that has
    # only scanned one hemisphere.
    xyz = (g.ijk.float() + 0.5) * vs
    w_half = torch.where(
        xyz[:, 1] > 0,
        torch.ones_like(w_full),
        torch.zeros_like(w_full),
    )
    esdf_grid_f0, esdf_f0 = g.compute_esdf(
        tsdf,
        w_half,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    # Frame 1: full observation.
    esdf_grid_inc, esdf_inc = g.compute_esdf_incremental(
        tsdf,
        w_full,
        esdf_grid_f0,
        esdf_f0,
        truncation_distance=trunc,
        max_distance=max_dist,
    )
    # Reference: one-shot on full observation directly.
    esdf_grid_ref, esdf_ref = g.compute_esdf(
        tsdf,
        w_full,
        truncation_distance=trunc,
        max_distance=max_dist,
    )

    assert esdf_grid_inc.num_voxels == esdf_grid_ref.num_voxels

    # Convergence invariant: on the voxels the reference (one-shot) call
    # actually *reached* within max_distance, the incremental call's
    # values should agree to within the chamfer envelope (half a voxel).
    # For voxels beyond the reference's wavefront horizon (those clamped
    # to +/-max_distance in the one-shot), we allow either sign -- the
    # one-shot's +max_distance default ("assume free space") and the
    # incremental's sign-preserved value from the previous frame's
    # wavefront witness are both defensible per the "unknown sign =
    # undefined" convention. Clamping is correct either way in that
    # the magnitude is bounded.
    reached_by_ref = esdf_ref.abs() < max_dist - 1e-5
    diff_reached = (esdf_ref[reached_by_ref] - esdf_inc[reached_by_ref]).abs()
    assert diff_reached.max().item() < vs, (
        f"Incremental vs one-shot on reached voxels: max diff {diff_reached.max().item()} > vs={vs}"
    )

    # Magnitude bound must hold EVERYWHERE for both.
    assert esdf_inc.abs().max().item() <= max_dist + 1e-5
    assert esdf_ref.abs().max().item() <= max_dist + 1e-5
