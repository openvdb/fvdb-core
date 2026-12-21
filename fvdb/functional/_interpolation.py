# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Functional API for sparse grid interpolation: sampling and splatting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from .. import _fvdb_cpp
from ..jagged_tensor import JaggedTensor

if TYPE_CHECKING:
    from ..grid import Grid
    from ..grid_batch import GridBatch


# ---------------------------------------------------------------------------
#  Autograd functions
# ---------------------------------------------------------------------------


# sample and splat differentiate with respect to their data and to the point positions. Both point
# gradients are one fused op per stencil (``sample_*_points_grad``): the gradient of
# sum_c point_weights[p, c] * s_c(x_p), where s interpolates per-voxel ``data``. For sample, data
# is the voxel data and the point weights the gradient of the samples; for splat, data is the
# gradient of the splatted grid and the point weights the splatted point data. Each Function keeps
# its own operand (voxel_data for sample, points_data for splat) and the points only when the
# points require grad.
#
# The backwards have no backward of their own. With ``create_graph``, each gradient that depends on
# something requiring grad is passed through _SecondDerivativeUnsupported, so differentiating it
# with respect to anything it depends on raises instead of silently dropping the second-order
# terms. Both gradients depend on the incoming gradient and the points; the point gradient also on
# the Function's own operand (voxel_data for sample, points_data for splat).


class _SecondDerivativeUnsupported(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, *depends_on):
        return grad.clone()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        raise RuntimeError(
            "fvdb sample/splat: second derivatives are not supported (the gradient of a sample or splat "
            "was itself differentiated)"
        )


def _guard_second_order(grad: torch.Tensor | None, *depends_on: torch.Tensor | None) -> torch.Tensor | None:
    differentiable = [t for t in depends_on if t is not None and t.requires_grad]
    if grad is None or not torch.is_grad_enabled() or not differentiable:
        return grad
    return _SecondDerivativeUnsupported.apply(grad, *differentiable)


def _sample_backward(ctx: Any, grad_output: torch.Tensor, splat_op, points_grad_op) -> tuple[torch.Tensor | None, ...]:
    # Tensors are saved only for the point gradient. Not touching ctx.saved_tensors otherwise keeps
    # the output reusable after a backward that freed the graph, as before points were differentiable.
    voxel_data, points = ctx.saved_tensors if ctx.needs_input_grad[3] else (None, None)
    grad_data = grad_points = None
    with torch.no_grad():
        if ctx.needs_input_grad[0]:
            grad_data = splat_op(ctx.grid_data, ctx.pts_impl, grad_output)
        if ctx.needs_input_grad[3]:
            grad_points = points_grad_op(ctx.grid_data, ctx.pts_impl, voxel_data, grad_output)
    grad_data = _guard_second_order(grad_data, grad_output, points)
    grad_points = _guard_second_order(grad_points, grad_output, voxel_data, points)
    return grad_data, None, None, grad_points


def _splat_backward(ctx: Any, grad_output: torch.Tensor, sample_op, points_grad_op) -> tuple[torch.Tensor | None, ...]:
    points_data, points = ctx.saved_tensors if ctx.needs_input_grad[3] else (None, None)
    grad_data = grad_points = None
    with torch.no_grad():
        if ctx.needs_input_grad[0]:
            grad_data = sample_op(ctx.grid_data, ctx.pts_impl, grad_output)[0]
        if ctx.needs_input_grad[3]:
            grad_points = points_grad_op(ctx.grid_data, ctx.pts_impl, grad_output, points_data)
    grad_data = _guard_second_order(grad_data, grad_output, points)
    grad_points = _guard_second_order(grad_points, grad_output, points_data, points)
    return grad_data, None, None, grad_points


class _SampleTrilinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voxel_data, grid_data, pts_impl, points):
        ctx.grid_data = grid_data
        ctx.pts_impl = pts_impl
        if ctx.needs_input_grad[3]:
            ctx.save_for_backward(voxel_data, points)
        result_list = _fvdb_cpp.sample_trilinear(grid_data, pts_impl, voxel_data)
        return result_list[0]

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_output,) = grad_outputs
        assert grad_output is not None
        return _sample_backward(
            ctx, grad_output.contiguous(), _fvdb_cpp.splat_trilinear, _fvdb_cpp.sample_trilinear_points_grad
        )


class _SplatTrilinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points_data, grid_data, pts_impl, points):
        ctx.grid_data = grid_data
        ctx.pts_impl = pts_impl
        if ctx.needs_input_grad[3]:
            ctx.save_for_backward(points_data, points)
        return _fvdb_cpp.splat_trilinear(grid_data, pts_impl, points_data)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_output,) = grad_outputs
        assert grad_output is not None
        return _splat_backward(
            ctx, grad_output.contiguous(), _fvdb_cpp.sample_trilinear, _fvdb_cpp.sample_trilinear_points_grad
        )


class _SampleBezierFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voxel_data, grid_data, pts_impl, points):
        ctx.grid_data = grid_data
        ctx.pts_impl = pts_impl
        if ctx.needs_input_grad[3]:
            ctx.save_for_backward(voxel_data, points)
        result_list = _fvdb_cpp.sample_bezier(grid_data, pts_impl, voxel_data)
        return result_list[0]

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_output,) = grad_outputs
        assert grad_output is not None
        return _sample_backward(
            ctx, grad_output.contiguous(), _fvdb_cpp.splat_bezier, _fvdb_cpp.sample_bezier_points_grad
        )


class _SplatBezierFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points_data, grid_data, pts_impl, points):
        ctx.grid_data = grid_data
        ctx.pts_impl = pts_impl
        if ctx.needs_input_grad[3]:
            ctx.save_for_backward(points_data, points)
        return _fvdb_cpp.splat_bezier(grid_data, pts_impl, points_data)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_output,) = grad_outputs
        assert grad_output is not None
        return _splat_backward(
            ctx, grad_output.contiguous(), _fvdb_cpp.sample_bezier, _fvdb_cpp.sample_bezier_points_grad
        )


class _SampleTrilinearWithGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voxel_data, grid_data, pts_impl):
        ctx.grid_data = grid_data
        ctx.pts_impl = pts_impl
        ctx.save_for_backward(voxel_data)
        result_list = _fvdb_cpp.sample_trilinear_with_grad(grid_data, pts_impl, voxel_data)
        return result_list[0], result_list[1]

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        grad_features, grad_grad_features = grad_outputs
        assert grad_features is not None and grad_grad_features is not None
        (voxel_data,) = ctx.saved_tensors
        grad_data = _fvdb_cpp.sample_trilinear_with_grad_bwd(
            ctx.grid_data, ctx.pts_impl, voxel_data, grad_features, grad_grad_features
        )
        return grad_data, None, None


class _SampleBezierWithGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voxel_data, grid_data, pts_impl):
        ctx.grid_data = grid_data
        ctx.pts_impl = pts_impl
        ctx.save_for_backward(voxel_data)
        result_list = _fvdb_cpp.sample_bezier_with_grad(grid_data, pts_impl, voxel_data)
        return result_list[0], result_list[1]

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        grad_features, grad_grad_features = grad_outputs
        assert grad_features is not None and grad_grad_features is not None
        (voxel_data,) = ctx.saved_tensors
        grad_data = _fvdb_cpp.sample_bezier_with_grad_bwd(
            ctx.grid_data, ctx.pts_impl, grad_features, grad_grad_features, voxel_data
        )
        return grad_data, None, None


class _SampleNearestFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voxel_data, grid_data, pts_impl):
        result_list = _fvdb_cpp.sample_nearest(grid_data, pts_impl, voxel_data)
        sampled_values = result_list[0]
        selected_indices = result_list[1]
        ctx.save_for_backward(selected_indices)
        ctx.voxel_shape = voxel_data.shape
        ctx.dtype = voxel_data.dtype
        ctx.device = voxel_data.device
        return sampled_values

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_output,) = grad_outputs
        assert grad_output is not None
        (selected_indices,) = ctx.saved_tensors
        grad_voxel_data = torch.zeros(ctx.voxel_shape, dtype=ctx.dtype, device=ctx.device)
        valid = selected_indices >= 0
        if valid.any():
            grad_voxel_data.index_add_(0, selected_indices[valid], grad_output[valid])
        return grad_voxel_data, None, None


# ---------------------------------------------------------------------------
#  Public API -- sample_nearest
# ---------------------------------------------------------------------------


def sample_nearest_batch(
    grid: GridBatch,
    points: JaggedTensor,
    voxel_data: JaggedTensor,
) -> JaggedTensor:
    """Sample voxel data at world-space points using nearest-neighbor lookup for a grid batch.

    For each query point the 8 nearest voxel centers are checked and the value of the closest active one is returned.
    When two or more active corners are equidistant, the corner encountered first in the stencil's zig-zag
    traversal order wins (the same ordering used by ``sample_trilinear``).
    Points where none of the 8 surrounding voxel centers are active return zero.

    Supports backpropagation w.r.t. ``voxel_data``. ``points`` get no gradient: the result is
    piecewise constant in their positions.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space query points, shape ``(B, -1, 3)``.
        voxel_data (JaggedTensor): Per-voxel feature data.

    Returns:
        result (JaggedTensor): Sampled values at each query point.

    .. seealso:: :func:`sample_nearest_single`
    """
    result = cast(torch.Tensor, _SampleNearestFn.apply(voxel_data.jdata, grid.data, points._impl))
    return points.jagged_like(result)


def sample_nearest_single(
    grid: Grid,
    points: torch.Tensor,
    voxel_data: torch.Tensor,
) -> torch.Tensor:
    """Sample voxel data at world-space points using nearest-neighbor lookup for a single grid.

    For each query point the 8 nearest voxel centers are checked and the value of the closest active one is returned.
    When two or more active corners are equidistant, the corner encountered first in the stencil's zig-zag
    traversal order wins (the same ordering used by ``sample_trilinear``).
    Points where none of the 8 surrounding voxel centers are active return zero.

    Supports backpropagation w.r.t. ``voxel_data``. ``points`` get no gradient: the result is
    piecewise constant in their positions.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space query points, shape ``(N, 3)``.
        voxel_data (torch.Tensor): Per-voxel feature data.

    Returns:
        result (torch.Tensor): Sampled values at each query point.

    .. seealso:: :func:`sample_nearest_batch`
    """
    pts_jt = JaggedTensor(points)
    vd_jt = JaggedTensor(voxel_data)
    return cast(torch.Tensor, _SampleNearestFn.apply(vd_jt.jdata, grid.data, pts_jt._impl))


# ---------------------------------------------------------------------------
#  Public API -- sample_trilinear
# ---------------------------------------------------------------------------


def sample_trilinear_batch(
    grid: GridBatch,
    points: JaggedTensor,
    voxel_data: JaggedTensor,
) -> JaggedTensor:
    """Sample voxel data at world-space points using trilinear interpolation for a grid batch.

    Supports backpropagation w.r.t. both ``voxel_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` jumps across the planes through voxel centres, where the trilinear weights
    have kinks.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space query points, shape ``(B, -1, 3)``.
        voxel_data (JaggedTensor): Per-voxel feature data.

    Returns:
        result (JaggedTensor): Interpolated values at each query point.

    .. seealso:: :func:`sample_trilinear_single`
    """
    result = cast(torch.Tensor, _SampleTrilinearFn.apply(voxel_data.jdata, grid.data, points._impl, points.jdata))
    return points.jagged_like(result)


def sample_trilinear_single(
    grid: Grid,
    points: torch.Tensor,
    voxel_data: torch.Tensor,
) -> torch.Tensor:
    """Sample voxel data at world-space points using trilinear interpolation for a single grid.

    Supports backpropagation w.r.t. both ``voxel_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` jumps across the planes through voxel centres, where the trilinear weights
    have kinks.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space query points, shape ``(N, 3)``.
        voxel_data (torch.Tensor): Per-voxel feature data.

    Returns:
        result (torch.Tensor): Interpolated values at each query point.

    .. seealso:: :func:`sample_trilinear_batch`
    """
    pts_jt = JaggedTensor(points)
    vd_jt = JaggedTensor(voxel_data)
    return cast(torch.Tensor, _SampleTrilinearFn.apply(vd_jt.jdata, grid.data, pts_jt._impl, points))


# ---------------------------------------------------------------------------
#  Public API -- sample_trilinear_with_grad
# ---------------------------------------------------------------------------


def sample_trilinear_with_grad_batch(
    grid: GridBatch,
    points: JaggedTensor,
    voxel_data: JaggedTensor,
) -> tuple[JaggedTensor, JaggedTensor]:
    """Sample with trilinear interpolation and return spatial gradients for a grid batch.

    Supports backpropagation w.r.t. ``voxel_data`` (not ``points``).

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space query points, shape ``(B, -1, 3)``.
        voxel_data (JaggedTensor): Per-voxel feature data.

    Returns:
        values (JaggedTensor): Interpolated values at each query point.
        gradients (JaggedTensor): Spatial gradients at each query point.

    .. seealso:: :func:`sample_trilinear_with_grad_single`
    """
    rd, rg = cast(
        tuple[torch.Tensor, torch.Tensor],
        _SampleTrilinearWithGradFn.apply(voxel_data.jdata, grid.data, points._impl),
    )
    return points.jagged_like(rd), points.jagged_like(rg)


def sample_trilinear_with_grad_single(
    grid: Grid,
    points: torch.Tensor,
    voxel_data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample with trilinear interpolation and return spatial gradients for a single grid.

    Supports backpropagation w.r.t. ``voxel_data`` (not ``points``).

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space query points, shape ``(N, 3)``.
        voxel_data (torch.Tensor): Per-voxel feature data.

    Returns:
        values (torch.Tensor): Interpolated values at each query point.
        gradients (torch.Tensor): Spatial gradients at each query point.

    .. seealso:: :func:`sample_trilinear_with_grad_batch`
    """
    pts_jt = JaggedTensor(points)
    vd_jt = JaggedTensor(voxel_data)
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        _SampleTrilinearWithGradFn.apply(vd_jt.jdata, grid.data, pts_jt._impl),
    )


# ---------------------------------------------------------------------------
#  Public API -- sample_bezier
# ---------------------------------------------------------------------------


def sample_bezier_batch(
    grid: GridBatch,
    points: JaggedTensor,
    voxel_data: JaggedTensor,
) -> JaggedTensor:
    """Sample voxel data at world-space points using Bezier interpolation for a grid batch.

    Supports backpropagation w.r.t. both ``voxel_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` is continuous: the Bezier weights are continuously differentiable.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space query points, shape ``(B, -1, 3)``.
        voxel_data (JaggedTensor): Per-voxel feature data.

    Returns:
        result (JaggedTensor): Interpolated values at each query point.

    .. seealso:: :func:`sample_bezier_single`
    """
    result = cast(torch.Tensor, _SampleBezierFn.apply(voxel_data.jdata, grid.data, points._impl, points.jdata))
    return points.jagged_like(result)


def sample_bezier_single(
    grid: Grid,
    points: torch.Tensor,
    voxel_data: torch.Tensor,
) -> torch.Tensor:
    """Sample voxel data at world-space points using Bezier interpolation for a single grid.

    Supports backpropagation w.r.t. both ``voxel_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` is continuous: the Bezier weights are continuously differentiable.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space query points, shape ``(N, 3)``.
        voxel_data (torch.Tensor): Per-voxel feature data.

    Returns:
        result (torch.Tensor): Interpolated values at each query point.

    .. seealso:: :func:`sample_bezier_batch`
    """
    pts_jt = JaggedTensor(points)
    vd_jt = JaggedTensor(voxel_data)
    return cast(torch.Tensor, _SampleBezierFn.apply(vd_jt.jdata, grid.data, pts_jt._impl, points))


# ---------------------------------------------------------------------------
#  Public API -- sample_bezier_with_grad
# ---------------------------------------------------------------------------


def sample_bezier_with_grad_batch(
    grid: GridBatch,
    points: JaggedTensor,
    voxel_data: JaggedTensor,
) -> tuple[JaggedTensor, JaggedTensor]:
    """Sample with Bezier interpolation and return spatial gradients for a grid batch.

    Supports backpropagation w.r.t. ``voxel_data`` (not ``points``).

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space query points, shape ``(B, -1, 3)``.
        voxel_data (JaggedTensor): Per-voxel feature data.

    Returns:
        values (JaggedTensor): Interpolated values at each query point.
        gradients (JaggedTensor): Spatial gradients at each query point.

    .. seealso:: :func:`sample_bezier_with_grad_single`
    """
    rd, rg = cast(
        tuple[torch.Tensor, torch.Tensor],
        _SampleBezierWithGradFn.apply(voxel_data.jdata, grid.data, points._impl),
    )
    return points.jagged_like(rd), points.jagged_like(rg)


def sample_bezier_with_grad_single(
    grid: Grid,
    points: torch.Tensor,
    voxel_data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample with Bezier interpolation and return spatial gradients for a single grid.

    Supports backpropagation w.r.t. ``voxel_data`` (not ``points``).

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space query points, shape ``(N, 3)``.
        voxel_data (torch.Tensor): Per-voxel feature data.

    Returns:
        values (torch.Tensor): Interpolated values at each query point.
        gradients (torch.Tensor): Spatial gradients at each query point.

    .. seealso:: :func:`sample_bezier_with_grad_batch`
    """
    pts_jt = JaggedTensor(points)
    vd_jt = JaggedTensor(voxel_data)
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        _SampleBezierWithGradFn.apply(vd_jt.jdata, grid.data, pts_jt._impl),
    )


# ---------------------------------------------------------------------------
#  Public API -- splat_trilinear
# ---------------------------------------------------------------------------


def splat_trilinear_batch(
    grid: GridBatch,
    points: JaggedTensor,
    points_data: JaggedTensor,
) -> JaggedTensor:
    """Splat point data into voxels using trilinear weights for a grid batch.

    Supports backpropagation w.r.t. both ``points_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` jumps across the planes through voxel centres, where the trilinear weights
    have kinks.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space point positions, shape ``(B, -1, 3)``.
        points_data (JaggedTensor): Per-point feature data to splat.

    Returns:
        result (JaggedTensor): Accumulated voxel data.

    .. seealso:: :func:`splat_trilinear_single`
    """
    result = cast(torch.Tensor, _SplatTrilinearFn.apply(points_data.jdata, grid.data, points._impl, points.jdata))
    return JaggedTensor(impl=grid.data.jagged_like(result))


def splat_trilinear_single(
    grid: Grid,
    points: torch.Tensor,
    points_data: torch.Tensor,
) -> torch.Tensor:
    """Splat point data into voxels using trilinear weights for a single grid.

    Supports backpropagation w.r.t. both ``points_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` jumps across the planes through voxel centres, where the trilinear weights
    have kinks.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space point positions, shape ``(N, 3)``.
        points_data (torch.Tensor): Per-point feature data to splat.

    Returns:
        result (torch.Tensor): Accumulated voxel data.

    .. seealso:: :func:`splat_trilinear_batch`
    """
    pts_jt = JaggedTensor(points)
    pd_jt = JaggedTensor(points_data)
    return cast(torch.Tensor, _SplatTrilinearFn.apply(pd_jt.jdata, grid.data, pts_jt._impl, points))


# ---------------------------------------------------------------------------
#  Public API -- splat_bezier
# ---------------------------------------------------------------------------


def splat_bezier_batch(
    grid: GridBatch,
    points: JaggedTensor,
    points_data: JaggedTensor,
) -> JaggedTensor:
    """Splat point data into voxels using Bezier weights for a grid batch.

    Supports backpropagation w.r.t. both ``points_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` is continuous: the Bezier weights are continuously differentiable.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        points (JaggedTensor): World-space point positions, shape ``(B, -1, 3)``.
        points_data (JaggedTensor): Per-point feature data to splat.

    Returns:
        result (JaggedTensor): Accumulated voxel data.

    .. seealso:: :func:`splat_bezier_single`
    """
    result = cast(torch.Tensor, _SplatBezierFn.apply(points_data.jdata, grid.data, points._impl, points.jdata))
    return JaggedTensor(impl=grid.data.jagged_like(result))


def splat_bezier_single(
    grid: Grid,
    points: torch.Tensor,
    points_data: torch.Tensor,
) -> torch.Tensor:
    """Splat point data into voxels using Bezier weights for a single grid.

    Supports backpropagation w.r.t. both ``points_data`` and ``points``. First derivatives only:
    differentiating a returned gradient with respect to anything it depends on raises. The gradient
    w.r.t. ``points`` is continuous: the Bezier weights are continuously differentiable.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        points (torch.Tensor): World-space point positions, shape ``(N, 3)``.
        points_data (torch.Tensor): Per-point feature data to splat.

    Returns:
        result (torch.Tensor): Accumulated voxel data.

    .. seealso:: :func:`splat_bezier_batch`
    """
    pts_jt = JaggedTensor(points)
    pd_jt = JaggedTensor(points_data)
    return cast(torch.Tensor, _SplatBezierFn.apply(pd_jt.jdata, grid.data, pts_jt._impl, points))
