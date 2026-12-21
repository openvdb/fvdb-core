# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Functional API for umbrella-Laplacian smoothing of per-voxel fields."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .. import _fvdb_cpp
from ..enums import SmoothingMode, _to_cpp_enum
from ..jagged_tensor import JaggedTensor
from ..types import NumericMaxRank1, NumericScalar

if TYPE_CHECKING:
    from ..grid import Grid
    from ..grid_batch import GridBatch


def _to_cpp_smoothing(smoothing_mode: SmoothingMode) -> "_fvdb_cpp.SmoothingMode":
    """Convert a public :class:`fvdb.SmoothingMode` to the bound C++ enum (matched by member name)."""
    return _to_cpp_enum(SmoothingMode, _fvdb_cpp.SmoothingMode, smoothing_mode)


def _boundary_values(boundary_values: NumericMaxRank1 | None, grid_count: int) -> torch.Tensor | None:
    """One boundary value per grid as a 1-D tensor, or ``None`` for zero flux.

    Python numbers and NumPy values go to the host explicitly (not PyTorch's default device), as
    float64 so they are rounded once, to the field's dtype; the op validates them there without a
    device synchronization. A tensor keeps its device (a device tensor costs one synchronization to
    validate). Boundary values get no gradient, so while grad mode is on a tensor that requires grad
    (alone or inside a sequence) raises ``ValueError`` rather than having its gradient dropped."""
    if boundary_values is None:
        return None
    if torch.is_grad_enabled():
        items = boundary_values if isinstance(boundary_values, (list, tuple)) else (boundary_values,)
        if any(isinstance(v, torch.Tensor) and v.requires_grad for v in items):
            raise ValueError("boundary values get no gradient; pass values that do not require grad")
    if isinstance(boundary_values, torch.Tensor):
        values = boundary_values
        if not values.is_floating_point():
            values = values.to(torch.float64)
    else:
        values = torch.as_tensor(boundary_values, dtype=torch.float64, device="cpu")
    if values.dim() == 0:
        values = values.expand(grid_count)
    return values


class _LaplacianSmoothFn(torch.autograd.Function):
    """Autograd wrapper for ``laplacian_smooth``.

    Every pass is affine in the field: ``(1 - w) I + (w / 6) Adj`` over active face neighbours, plus,
    for inactive faces, a constant ``-/+b`` picked by the sign of the centre value (with boundary
    values; zero derivative almost everywhere) or the centre value itself (without them; a diagonal
    term). ``Adj`` is the symmetric active-face adjacency, and every pass of every mode is an affine
    function of the same symmetric matrix, so the passes commute and the Jacobian is symmetric. The
    backward is therefore the same smoothing applied to the gradient: with zero boundary values when
    boundary values were given, so inactive faces contribute nothing, and with zero flux again
    otherwise, which reproduces the diagonal term. It goes through this Function again, so double
    backward works too.
    """

    @staticmethod
    def forward(ctx, data, grid_data, field_impl, iterations, cpp_mode, boundary):
        ctx.grid_data = grid_data
        ctx.iterations = iterations
        ctx.cpp_mode = cpp_mode
        ctx.boundary_shape = boundary.shape if boundary is not None else None
        return _fvdb_cpp.laplacian_smooth(grid_data, field_impl, iterations, cpp_mode, boundary).jdata

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_output,) = grad_outputs
        assert grad_output is not None  # grads are materialized (the default)
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        grad_output = grad_output.contiguous()
        # With boundary values, inactive faces read a constant -/+b and contribute nothing to the adjoint, so
        # pass zeros, explicitly on the host so the op validates them without a device synchronization.
        # Without them, passing None again reproduces the zero-flux diagonal term.
        if ctx.boundary_shape is None:
            zero_boundary = None
        else:
            zero_boundary = torch.zeros(ctx.boundary_shape, dtype=torch.float64, device="cpu")
        # The forward checked that the field splits between grids as the grid does, so the grid's own
        # offsets fit the gradient and take the op's no-sync path.
        grad_impl = ctx.grid_data.jagged_like(grad_output)
        grad = _LaplacianSmoothFn.apply(
            grad_output, ctx.grid_data, grad_impl, ctx.iterations, ctx.cpp_mode, zero_boundary
        )
        return grad, None, None, None, None, None


def laplacian_smooth_batch(
    grid: GridBatch,
    field: JaggedTensor,
    iterations: int = 1,
    smoothing_mode: SmoothingMode = SmoothingMode.MEAN_CURVATURE,
    boundary_values: NumericMaxRank1 | None = None,
) -> JaggedTensor:
    """Smooth a per-voxel field on a grid batch with the 6-neighbour umbrella Laplacian.

    Each pass moves every voxel toward the mean of its six face neighbours,
    ``out = (1 - w) * in + w * mean(neighbours)``, reading the field as it was before the pass, and
    treats every channel independently. :attr:`~fvdb.SmoothingMode.MEAN_CURVATURE` applies one
    pass with ``w = 1`` per iteration (on a signed distance field this approximates
    mean-curvature flow, which shrinks surfaces); :attr:`~fvdb.SmoothingMode.TAUBIN` applies a
    ``w = 0.5`` pass followed by a ``w = -0.53`` pass per iteration, which smooths with much less
    shrinkage. The grid topology is unchanged.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        field (JaggedTensor): Per-voxel values with ``jdata`` of shape ``(N,)`` or ``(N, C)``,
            ``float32`` or ``float64``.
        iterations (int): Number of smoothing iterations (``0`` returns a copy).
        smoothing_mode (SmoothingMode): The smoothing schedule each iteration applies.
        boundary_values (NumericMaxRank1 | None): How an inactive face
            neighbour is read. ``None`` (default) reads it as the centre voxel's own value, so the
            face contributes nothing (zero flux) -- the natural choice for features, colours and
            other unsigned data. A non-negative value ``b`` (one for the whole batch, or one per
            grid) reads it as ``-b`` beside a negative centre value and ``+b`` otherwise (sign
            continuation). Use this for signed fields: for a narrow-band SDF pass
            ``band * voxel_size`` so the inactive inside and outside of the band continue the
            adjacent sign, as :meth:`~fvdb.GridBatch.reinitialize_sdf` assumes.

    Returns:
        smoothed (JaggedTensor): The smoothed field, same shape and per-voxel ordering as ``field``.

    Note:
        * Smoothing moves the zero crossing of a signed field and breaks ``|grad phi| = 1``. To
          smooth an SDF, redistance afterwards::

              sdf = grid.reinitialize_sdf(field, band=band)
              bw = [band * float(grid.voxel_size_at(i)[0]) for i in range(grid.grid_count)]
              sdf = grid.laplacian_smooth(sdf, iterations=n, boundary_values=bw)
              sdf = grid.reinitialize_sdf(sdf, band=band)

        * With ``w = 1`` the update replaces each voxel with its neighbour mean, which does not
          damp a field that alternates sign from voxel to voxel. Use :attr:`~fvdb.SmoothingMode.TAUBIN`
          for such data.
        * The weights are uniform and do not depend on the voxel size. NaN/Inf values are not
          rejected and spread to their face neighbours each pass. CUDA only.
        * Differentiable with respect to ``field``. The smoothing is affine in the field with a
          symmetric Jacobian, so the backward is the same smoothing applied to the incoming gradient
          (with zero boundary values when boundary values were given, zero flux otherwise) and costs
          one forward call with no synchronization. The sign that selects ``-b`` or ``+b`` for an
          inactive face is piecewise constant, so it contributes no gradient. ``boundary_values``
          get no gradient: while grad mode is on, a tensor that requires grad raises ``ValueError``.
        * Synchronization: none when ``field`` shares the grid's offsets and ``boundary_values`` are
          Python numbers or a host tensor. A field shares them when it is built with
          :meth:`~fvdb.GridBatch.jagged_like`, or comes from such a field: ``laplacian_smooth`` and
          ``reinitialize_sdf`` return their input field's offsets. :meth:`~fvdb.GridBatch.voxel_size_at`
          reads the host copy of a grid's voxel size, so the recipe above stays sync-free;
          ``grid.voxel_sizes`` is on the device. A batch field with its own offsets (for example
          one assembled from a list of tensors) costs one synchronization to check its per-grid
          split, and a device ``boundary_values`` tensor costs one to validate.

    .. seealso:: :func:`laplacian_smooth_single`, :func:`reinitialize_sdf_batch`
    """
    boundary = _boundary_values(boundary_values, grid.grid_count)
    out = _LaplacianSmoothFn.apply(
        field.jdata, grid.data, field._impl, iterations, _to_cpp_smoothing(smoothing_mode), boundary
    )
    return JaggedTensor(impl=field._impl.jagged_like(out))


def laplacian_smooth_single(
    grid: Grid,
    field: torch.Tensor,
    iterations: int = 1,
    smoothing_mode: SmoothingMode = SmoothingMode.MEAN_CURVATURE,
    boundary_value: NumericScalar | None = None,
) -> torch.Tensor:
    """Smooth a per-voxel field on a single grid with the 6-neighbour umbrella Laplacian.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        field (torch.Tensor): Per-voxel values, shape ``(num_voxels,)`` or ``(num_voxels, C)``,
            ``float32`` or ``float64``.
        iterations (int): Number of smoothing iterations (``0`` returns a copy).
        smoothing_mode (SmoothingMode): The smoothing schedule each iteration applies.
        boundary_value (NumericScalar | None): How an inactive face neighbour is read: ``None`` (default)
            for zero flux, or a non-negative ``b`` read as ``-b`` beside a negative centre value and
            ``+b`` otherwise. For a narrow-band SDF pass ``band * voxel_size``.

    Returns:
        smoothed (torch.Tensor): The smoothed field, same shape and per-voxel ordering as ``field``.

    Note:
        See :func:`laplacian_smooth_batch` for the update and the boundary rules.

    .. seealso:: :func:`laplacian_smooth_batch`, :func:`reinitialize_sdf_single`
    """
    if not isinstance(field, torch.Tensor):
        raise TypeError(f"field must be a torch.Tensor, got {type(field).__name__}")
    boundary = _boundary_values(boundary_value, 1)
    if field.dim() > 0 and field.shape[0] == grid.num_voxels and field.device == grid.device:
        # Shares the grid's offsets, so no device work; JaggedTensor(field) would build them on the
        # device and synchronize.
        field_impl = grid.data.jagged_like(field)
    else:
        field_impl = JaggedTensor(field)._impl  # let the op report the mismatch
    return _LaplacianSmoothFn.apply(
        field, grid.data, field_impl, iterations, _to_cpp_smoothing(smoothing_mode), boundary
    )
