# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Functional API for ray operations on sparse grids."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from .. import _fvdb_cpp
from ..jagged_tensor import JaggedTensor

if TYPE_CHECKING:
    from ..grid import Grid
    from ..grid_batch import GridBatch


# ---------------------------------------------------------------------------
#  Autograd: ray_implicit_intersection w.r.t. the grid scalars
# ---------------------------------------------------------------------------


def _hit_time_scalar_grad(
    scalars: torch.Tensor, hit_indices: torch.Tensor, hit_times: torch.Tensor, grad_times: torch.Tensor
) -> torch.Tensor:
    """Gradient of the hit times w.r.t. the scalars, in differentiable PyTorch (so double backward works).

    A contiguous hit is t = t_cur + lam (t_prev - t_cur) with lam = s_cur / (s_cur - s_prev), so
    dt/ds_prev = (t_prev - t_cur) s_cur / (s_cur - s_prev)^2 and
    dt/ds_cur = -(t_prev - t_cur) s_prev / (s_cur - s_prev)^2. Rays with indices -1 (no hit, or a hit
    snapped to bracket-entry time) contribute nothing; they are masked, not filtered, so the
    backward never synchronizes with the device.
    """
    if scalars.shape[0] == 0:  # empty grid: every index is -1 and there is nothing to gather
        return torch.zeros_like(scalars)
    compute = hit_times.dtype  # the kernel's opmath type: float32 for half rays
    valid = hit_indices[:, 0] >= 0
    index = hit_indices.clamp(min=0)
    s = scalars.to(compute)
    s_prev, s_cur = s[index[:, 0]], s[index[:, 1]]
    t_prev, t_cur = hit_times.unbind(-1)
    denom = torch.where(valid, s_cur - s_prev, torch.ones_like(s_cur))
    scale = torch.where(valid, grad_times.to(compute) * (t_prev - t_cur) / (denom * denom), torch.zeros_like(s_cur))
    # In place on one fresh accumulator, so the backward holds one grid-sized tensor (plus an
    # opmath copy of the scalars for half); autograd still tracks it for double backward.
    grad = torch.zeros_like(s)
    grad.index_add_(0, index[:, 0], scale * s_cur)
    grad.index_add_(0, index[:, 1], -scale * s_prev)
    return grad.to(scalars.dtype)


class _RayImplicitIntersectionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scalars, grid_data, origins_impl, directions_impl, scalars_impl, eps):
        times, hit_indices, hit_times = _fvdb_cpp.ray_implicit_intersection_with_hits(
            grid_data, origins_impl, directions_impl, scalars_impl, eps
        )
        ctx.save_for_backward(scalars, hit_indices, hit_times)
        return times.jdata

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_times,) = grad_outputs
        assert grad_times is not None  # grads are materialized (the default)
        scalars, hit_indices, hit_times = ctx.saved_tensors
        return _hit_time_scalar_grad(scalars, hit_indices, hit_times, grad_times), None, None, None, None, None


def _ray_implicit_times(scalars, grid_data, origins_impl, directions_impl, scalars_impl, eps) -> torch.Tensor:
    """Hit times, through the autograd Function only when a gradient w.r.t. the scalars is wanted.

    The choice is made here because inside ``forward`` grad mode is always off and
    ``ctx.needs_input_grad`` ignores ``torch.no_grad()``: deciding there would record hits (and save
    them) on every evaluation call with trainable scalars.
    """
    if torch.is_grad_enabled() and scalars.requires_grad:
        return cast(
            torch.Tensor,
            _RayImplicitIntersectionFn.apply(scalars, grid_data, origins_impl, directions_impl, scalars_impl, eps),
        )
    return _fvdb_cpp.ray_implicit_intersection(grid_data, origins_impl, directions_impl, scalars_impl, eps).jdata


# ---------------------------------------------------------------------------
#  Batch variants (GridBatch + JaggedTensor)
# ---------------------------------------------------------------------------


def voxels_along_rays_batch(
    grid: GridBatch,
    ray_origins: JaggedTensor,
    ray_directions: JaggedTensor,
    max_voxels: int,
    eps: float = 0.0,
    return_ijk: bool = False,
    cumulative: bool = False,
) -> tuple[JaggedTensor, JaggedTensor]:
    """Enumerate voxels intersected by rays using a DDA traversal on a grid batch.

    Args:
        grid (GridBatch): The grid batch to trace through.
        ray_origins (JaggedTensor): Ray origin positions, shape ``(B, -1, 3)``.
        ray_directions (JaggedTensor): Ray direction vectors, shape ``(B, -1, 3)``.
        max_voxels (int): Maximum number of voxels to return per ray.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.
        return_ijk (bool): If ``True``, return voxel coordinates instead of linear indices.
        cumulative (bool): If ``True``, return cumulative indices across the batch.

    Returns:
        voxels (JaggedTensor): Voxel coordinates or linear indices per ray hit.
        distances (JaggedTensor): ``(t_entry, t_exit)`` pairs per ray hit.

    .. seealso:: :func:`voxels_along_rays_single`
    """
    grid_data = grid.data
    result = _fvdb_cpp.voxels_along_rays(
        grid_data, ray_origins._impl, ray_directions._impl, max_voxels, eps, return_ijk, cumulative
    )
    return JaggedTensor(impl=result[0]), JaggedTensor(impl=result[1])


def segments_along_rays_batch(
    grid: GridBatch,
    ray_origins: JaggedTensor,
    ray_directions: JaggedTensor,
    max_segments: int,
    eps: float = 0.0,
) -> JaggedTensor:
    """Return continuous segments of ray traversal through a grid batch.

    Args:
        grid (GridBatch): The grid batch to trace through.
        ray_origins (JaggedTensor): Ray origin positions, shape ``(B, -1, 3)``.
        ray_directions (JaggedTensor): Ray direction vectors, shape ``(B, -1, 3)``.
        max_segments (int): Maximum number of segments to return per ray.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.

    Returns:
        segments (JaggedTensor): ``(t_start, t_end)`` pairs per ray segment.

    .. seealso:: :func:`segments_along_rays_single`
    """
    grid_data = grid.data
    return JaggedTensor(
        impl=_fvdb_cpp.segments_along_rays(grid_data, ray_origins._impl, ray_directions._impl, max_segments, eps)
    )


def uniform_ray_samples_batch(
    grid: GridBatch,
    ray_origins: JaggedTensor,
    ray_directions: JaggedTensor,
    t_min: JaggedTensor,
    t_max: JaggedTensor,
    step_size: float,
    cone_angle: float = 0.0,
    include_end_segments: bool = True,
    return_midpoints: bool = False,
    eps: float = 0.0,
) -> JaggedTensor:
    """Generate uniformly spaced samples along rays that intersect active voxels of a grid batch.

    Args:
        grid (GridBatch): The grid batch to sample through.
        ray_origins (JaggedTensor): Ray origin positions, shape ``(B, -1, 3)``.
        ray_directions (JaggedTensor): Ray direction vectors, shape ``(B, -1, 3)``.
        t_min (JaggedTensor): Minimum ray distances per ray.
        t_max (JaggedTensor): Maximum ray distances per ray.
        step_size (float): Distance between consecutive samples.
        cone_angle (float): Cone angle for mip-mapping. Default ``0.0``.
        include_end_segments (bool): Include segment endpoints. Default ``True``.
        return_midpoints (bool): Return midpoints instead of boundaries. Default ``False``.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.

    Returns:
        samples (JaggedTensor): Sample distances along each ray.

    .. seealso:: :func:`uniform_ray_samples_single`
    """
    grid_data = grid.data
    return JaggedTensor(
        impl=_fvdb_cpp.uniform_ray_samples(
            grid_data,
            ray_origins._impl,
            ray_directions._impl,
            t_min._impl,
            t_max._impl,
            step_size,
            cone_angle,
            include_end_segments,
            return_midpoints,
            eps,
        )
    )


def ray_implicit_intersection_batch(
    grid: GridBatch,
    ray_origins: JaggedTensor,
    ray_directions: JaggedTensor,
    grid_scalars: JaggedTensor,
    eps: float = 0.0,
) -> JaggedTensor:
    """Find ray intersections with an implicit surface defined by grid scalars on a grid batch.

    The first valid (non-NaN) voxel sampled along each ray seeds the sign reference, and the first
    subsequent voxel with the opposite sign is reported as the intersection. Both "positive outside"
    and "negative outside" SDF conventions are therefore handled identically, and a ray that enters
    the bbox already inside the surface is reported at the *exit* of the surface along the ray.

    Supports backpropagation w.r.t. ``grid_scalars``. A hit between two consecutive valid voxels is
    interpolated linearly between their (time, value) pairs, so its gradient reaches those two
    scalars. A hit after a gap snaps to the voxel's entry time and, like a ray with no hit, gets no
    gradient. Ray origins and directions get no gradient.

    Args:
        grid (GridBatch): The grid batch defining the implicit surface topology.
        ray_origins (JaggedTensor): Ray origin positions, shape ``(B, -1, 3)``.
        ray_directions (JaggedTensor): Ray direction vectors, shape ``(B, -1, 3)``.
        grid_scalars (JaggedTensor): Per-voxel scalar values defining the implicit surface.
        eps (float): Minimum span ``t1 - t0`` of a voxel along the ray (in units of the ray
            parameter); shorter spans are skipped. A hit whose previous valid voxel does not end
            where the hit voxel begins snaps to the hit voxel's entry time (no gradient). Must be
            finite and non-negative. Default ``0.0``.

    Returns:
        distances (JaggedTensor): Intersection distance per ray, or ``-1`` if no intersection
            (every ray, for a grid with no voxels).

    .. seealso:: :func:`ray_implicit_intersection_single`
    """
    times = _ray_implicit_times(
        grid_scalars.jdata, grid.data, ray_origins._impl, ray_directions._impl, grid_scalars._impl, eps
    )
    return ray_origins.jagged_like(times)


def rays_intersect_voxels_batch(
    grid: GridBatch,
    ray_origins: JaggedTensor,
    ray_directions: JaggedTensor,
    eps: float = 0.0,
) -> JaggedTensor:
    """Check whether rays hit any voxels in a grid batch.

    Args:
        grid (GridBatch): The grid batch to test against.
        ray_origins (JaggedTensor): Ray origin positions, shape ``(B, -1, 3)``.
        ray_directions (JaggedTensor): Ray direction vectors, shape ``(B, -1, 3)``.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.

    Returns:
        hit (JaggedTensor): Boolean mask indicating whether each ray hit a voxel.

    .. seealso:: :func:`rays_intersect_voxels_single`
    """
    _, ray_times = voxels_along_rays_batch(
        grid,
        ray_origins=ray_origins,
        ray_directions=ray_directions,
        max_voxels=1,
        eps=eps,
        return_ijk=False,
        cumulative=False,
    )
    did_hit = (ray_times.joffsets[1:] - ray_times.joffsets[:-1]) > 0
    return ray_origins.jagged_like(did_hit)


# ---------------------------------------------------------------------------
#  Single variants (Grid + torch.Tensor)
# ---------------------------------------------------------------------------


def voxels_along_rays_single(
    grid: Grid,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    max_voxels: int,
    eps: float = 0.0,
    return_ijk: bool = False,
) -> tuple[JaggedTensor, JaggedTensor]:
    """Enumerate voxels intersected by rays using a DDA traversal on a single grid.

    Args:
        grid (Grid): The single grid to trace through.
        ray_origins (torch.Tensor): Ray origin positions, shape ``(N, 3)``.
        ray_directions (torch.Tensor): Ray direction vectors, shape ``(N, 3)``.
        max_voxels (int): Maximum number of voxels to return per ray.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.
        return_ijk (bool): If ``True``, return voxel coordinates instead of linear indices.

    Returns:
        voxels (JaggedTensor): Voxel coordinates or linear indices per ray hit.
        distances (JaggedTensor): ``(t_entry, t_exit)`` pairs per ray hit.

    .. seealso:: :func:`voxels_along_rays_batch`
    """
    grid_data = grid.data
    origins_jt = JaggedTensor(ray_origins)
    directions_jt = JaggedTensor(ray_directions)
    result = _fvdb_cpp.voxels_along_rays(
        grid_data, origins_jt._impl, directions_jt._impl, max_voxels, eps, return_ijk, False
    )
    return JaggedTensor(impl=result[0]), JaggedTensor(impl=result[1])


def segments_along_rays_single(
    grid: Grid,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    max_segments: int,
    eps: float = 0.0,
) -> JaggedTensor:
    """Return continuous segments of ray traversal through a single grid.

    Args:
        grid (Grid): The single grid to trace through.
        ray_origins (torch.Tensor): Ray origin positions, shape ``(N, 3)``.
        ray_directions (torch.Tensor): Ray direction vectors, shape ``(N, 3)``.
        max_segments (int): Maximum number of segments to return per ray.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.

    Returns:
        segments (JaggedTensor): ``(t_start, t_end)`` pairs per ray segment.

    .. seealso:: :func:`segments_along_rays_batch`
    """
    grid_data = grid.data
    origins_jt = JaggedTensor(ray_origins)
    directions_jt = JaggedTensor(ray_directions)
    return JaggedTensor(
        impl=_fvdb_cpp.segments_along_rays(grid_data, origins_jt._impl, directions_jt._impl, max_segments, eps)
    )


def uniform_ray_samples_single(
    grid: Grid,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    t_min: torch.Tensor,
    t_max: torch.Tensor,
    step_size: float,
    cone_angle: float = 0.0,
    include_end_segments: bool = True,
    return_midpoints: bool = False,
    eps: float = 0.0,
) -> JaggedTensor:
    """Generate uniformly spaced samples along rays that intersect active voxels of a single grid.

    Args:
        grid (Grid): The single grid to sample through.
        ray_origins (torch.Tensor): Ray origin positions, shape ``(N, 3)``.
        ray_directions (torch.Tensor): Ray direction vectors, shape ``(N, 3)``.
        t_min (torch.Tensor): Minimum ray distances per ray.
        t_max (torch.Tensor): Maximum ray distances per ray.
        step_size (float): Distance between consecutive samples.
        cone_angle (float): Cone angle for mip-mapping. Default ``0.0``.
        include_end_segments (bool): Include segment endpoints. Default ``True``.
        return_midpoints (bool): Return midpoints instead of boundaries. Default ``False``.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.

    Returns:
        samples (JaggedTensor): Sample distances along each ray.

    .. seealso:: :func:`uniform_ray_samples_batch`
    """
    grid_data = grid.data
    origins_jt = JaggedTensor(ray_origins)
    directions_jt = JaggedTensor(ray_directions)
    t_min_jt = JaggedTensor(t_min)
    t_max_jt = JaggedTensor(t_max)
    return JaggedTensor(
        impl=_fvdb_cpp.uniform_ray_samples(
            grid_data,
            origins_jt._impl,
            directions_jt._impl,
            t_min_jt._impl,
            t_max_jt._impl,
            step_size,
            cone_angle,
            include_end_segments,
            return_midpoints,
            eps,
        )
    )


def ray_implicit_intersection_single(
    grid: Grid,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    grid_scalars: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """Find ray intersections with an implicit surface defined by grid scalars on a single grid.

    The first valid (non-NaN) voxel sampled along each ray seeds the sign reference, and the first
    subsequent voxel with the opposite sign is reported as the intersection. Both "positive outside"
    and "negative outside" SDF conventions are therefore handled identically, and a ray that enters
    the bbox already inside the surface is reported at the *exit* of the surface along the ray.

    Supports backpropagation w.r.t. ``grid_scalars``. A hit between two consecutive valid voxels is
    interpolated linearly between their (time, value) pairs, so its gradient reaches those two
    scalars. A hit after a gap snaps to the voxel's entry time and, like a ray with no hit, gets no
    gradient. Ray origins and directions get no gradient.

    Args:
        grid (Grid): The single grid defining the implicit surface topology.
        ray_origins (torch.Tensor): Ray origin positions, shape ``(N, 3)``.
        ray_directions (torch.Tensor): Ray direction vectors, shape ``(N, 3)``.
        grid_scalars (torch.Tensor): Per-voxel scalar values defining the implicit surface.
        eps (float): Minimum span ``t1 - t0`` of a voxel along the ray (in units of the ray
            parameter); shorter spans are skipped. A hit whose previous valid voxel does not end
            where the hit voxel begins snaps to the hit voxel's entry time (no gradient). Must be
            finite and non-negative. Default ``0.0``.

    Returns:
        distances (torch.Tensor): Intersection distance per ray, or ``-1`` if no intersection
            (every ray, for a grid with no voxels).

    .. seealso:: :func:`ray_implicit_intersection_batch`
    """
    origins_jt = JaggedTensor(ray_origins)
    directions_jt = JaggedTensor(ray_directions)
    scalars_jt = JaggedTensor(grid_scalars)
    return _ray_implicit_times(grid_scalars, grid.data, origins_jt._impl, directions_jt._impl, scalars_jt._impl, eps)


def rays_intersect_voxels_single(
    grid: Grid,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """Check whether rays hit any voxels in a single grid.

    Args:
        grid (Grid): The single grid to test against.
        ray_origins (torch.Tensor): Ray origin positions, shape ``(N, 3)``.
        ray_directions (torch.Tensor): Ray direction vectors, shape ``(N, 3)``.
        eps (float): Small offset to avoid self-intersection. Default ``0.0``.

    Returns:
        hit (torch.Tensor): Boolean mask indicating whether each ray hit a voxel.

    .. seealso:: :func:`rays_intersect_voxels_batch`
    """
    _, ray_times = voxels_along_rays_single(
        grid,
        ray_origins=ray_origins,
        ray_directions=ray_directions,
        max_voxels=1,
        eps=eps,
        return_ijk=False,
    )
    did_hit = (ray_times.joffsets[1:] - ray_times.joffsets[:-1]) > 0
    return did_hit
