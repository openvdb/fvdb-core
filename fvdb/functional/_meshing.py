# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Functional API for meshing and TSDF integration on sparse grids."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any

import torch

from .. import _fvdb_cpp
from ..jagged_tensor import JaggedTensor

if TYPE_CHECKING:
    from ..grid import Grid
    from ..grid_batch import GridBatch


# ``sdfInterp`` in MarchingCubes.cu snaps a vertex to a voxel centre, where it does not move with the field, when
# an endpoint value is within this distance of the level (it also tests the endpoint difference, which cannot be
# that small across a sign change once both endpoints pass). The kernel compares against the float32 literal
# ``1.0e-5f``, so this is that value, not exactly 1e-5; computed without torch so importing allocates nothing.
_MC_SNAP_EPS: float = struct.unpack("f", struct.pack("f", 1.0e-5))[0]


class _MarchingCubesVerticesFn(torch.autograd.Function):
    """Attach the field gradient to the vertices the marching-cubes kernel produced.

    Each vertex lies on the grid edge between active voxels ``a`` and ``b`` given by its edge key, at
    ``v = p_a + t (p_b - p_a)`` with ``t = f_a / (f_a - f_b)`` and ``f = field - level``. ``f_a`` and
    ``f_b`` have opposite signs, so the denominator does not vanish. With the mesh topology fixed,

        dv/df_a = -f_b / (f_a - f_b)^2 (p_b - p_a),    dv/df_b = f_a / (f_a - f_b)^2 (p_b - p_a),

    and ``p_b - p_a = (ijk_b - ijk_a) * voxel_size``. Vertices the kernel snapped to a voxel centre
    get no gradient. ``f`` is computed in the field's dtype, as the kernel does, so the snap tests agree
    with it. The forward returns a copy of the kernel's vertices.

    On CUDA the backward is one kernel (``marching_cubes_backward``) that decodes each vertex's
    endpoint voxels through the grid's VoxelBlockManagers and adds into the field gradient with
    atomics. The torch formulation below serves the CPU, deterministic mode (``index_add_`` is
    deterministic there; the kernel's atomics are not) and double backward (``create_graph=True``,
    when grad mode is on inside the backward): it is built from differentiable torch ops with a
    guarded denominator.
    """

    @staticmethod
    def forward(ctx, field_data, vertices, edge_keys, grid_data, level):
        ctx.save_for_backward(field_data, edge_keys)
        ctx.grid_data = grid_data
        ctx.level = level
        return vertices.clone()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        (grad_vertices,) = grad_outputs
        assert grad_vertices is not None  # grads are materialized (the default)
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        field_data, edge_keys = ctx.saved_tensors
        if field_data.is_cuda and not torch.is_grad_enabled() and not torch.are_deterministic_algorithms_enabled():
            grad = _fvdb_cpp.marching_cubes_backward(
                ctx.grid_data, field_data, edge_keys, grad_vertices.contiguous(), ctx.level
            )
            return grad.reshape(field_data.shape), None, None, None, None
        compute_dtype = torch.promote_types(field_data.dtype, torch.float32)
        flat = field_data.reshape(-1)
        batch_idx, idx_a, idx_b = edge_keys[:, 0], edge_keys[:, 1], edge_keys[:, 2]
        # The kernel subtracts static_cast<scalar_t>(level) in the field's dtype. Round the level to that dtype
        # first, as a host 0-dim tensor: a bare Python float would stay in float32 inside a CUDA half kernel, so
        # the snap tests would disagree with the kernel's. A host scalar needs no device copy.
        level = torch.tensor(ctx.level, dtype=field_data.dtype)
        f_a = (flat[idx_a] - level).to(compute_dtype)
        f_b = (flat[idx_b] - level).to(compute_dtype)

        ijk = _fvdb_cpp.active_grid_coords(ctx.grid_data).jdata
        voxel_sizes = ctx.grid_data.voxel_sizes.to(device=flat.device, dtype=compute_dtype)
        edge = (ijk[idx_b] - ijk[idx_a]).to(compute_dtype) * voxel_sizes[batch_idx]

        denom = f_a - f_b
        snapped = (f_a.abs() < _MC_SNAP_EPS) | (f_b.abs() < _MC_SNAP_EPS) | (denom.abs() < _MC_SNAP_EPS)
        g_edge = (grad_vertices.to(compute_dtype) * edge).sum(dim=-1)
        # Guard the denominator, not just the result, so double backward through torch.where sees no inf/NaN.
        safe_denom = torch.where(snapped, torch.ones_like(denom), denom)
        g_edge = torch.where(snapped, torch.zeros_like(g_edge), g_edge / (safe_denom * safe_denom))

        grad_flat = torch.zeros(flat.shape, dtype=compute_dtype, device=flat.device)
        grad_flat.index_add_(0, idx_a, -f_b * g_edge)
        grad_flat.index_add_(0, idx_b, f_a * g_edge)
        return grad_flat.to(field_data.dtype).reshape(field_data.shape), None, None, None, None


def _marching_cubes(grid_data, field_impl, field_data: torch.Tensor, level: float):
    """Run the kernel and, when ``field_data`` needs a gradient, connect the vertices to it."""
    result = _fvdb_cpp.marching_cubes(grid_data, field_impl, level)
    if not (field_data.requires_grad and torch.is_grad_enabled()):
        return result[0], result[1], result[2]
    vertices = _MarchingCubesVerticesFn.apply(field_data, result[0].jdata, result[2].jdata, grid_data, float(level))
    return result[0].jagged_like(vertices), result[1], result[2]


# ---------------------------------------------------------------------------
#  Batch API  (GridBatch + JaggedTensor)
# ---------------------------------------------------------------------------


def marching_cubes_batch(
    grid: GridBatch,
    field: JaggedTensor,
    level: float = 0.0,
) -> tuple[JaggedTensor, JaggedTensor, JaggedTensor]:
    """Extract isosurface meshes using marching cubes on a grid batch.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        field (JaggedTensor): Per-voxel scalar field values.
        level (float): Isovalue at which to extract the surface. Default ``0.0``.

    Returns:
        vertices (JaggedTensor): Mesh vertex positions, shape ``(B, -1, 3)``.
        faces (JaggedTensor): Triangle face indices.
        vertex_edge_keys (JaggedTensor): Edge keys used to deduplicate mesh
            vertices, dtype ``torch.int64``, shape ``(B, -1, 3)``. Each row
            ``[batch_idx, voxel_a, voxel_b]`` identifies the grid edge on which
            the vertex was interpolated, where ``voxel_a`` and ``voxel_b`` are
            flat voxel indices of the two endpoint voxels (``voxel_a >=
            voxel_b``). This can be used to map mesh vertices back to the grid
            edges and voxels they originated from.

    Note:
        ``vertices`` are differentiable with respect to ``field``. Each vertex is the linear
        interpolation ``p_a + t (p_b - p_a)``, ``t = f_a / (f_a - f_b)`` with ``f = field - level``,
        between the voxel centres of its edge key, and its gradient flows to ``f_a`` and ``f_b`` with
        the mesh topology held fixed: a gradient step that changes the sign of a voxel changes the
        mesh, which the gradient does not see. When ``field - level`` at either endpoint voxel is
        within ``1e-5`` of zero (computed in the field's precision), the kernel snaps the vertex to a
        voxel centre and it gets no gradient. ``level`` gets no gradient.

    .. seealso:: :func:`marching_cubes_single`
    """
    vertices, faces, keys = _marching_cubes(grid.data, field._impl, field.jdata, level)
    return JaggedTensor(impl=vertices), JaggedTensor(impl=faces), JaggedTensor(impl=keys)


def marching_cubes_single(
    grid: Grid,
    field: torch.Tensor,
    level: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract isosurface mesh using marching cubes on a single grid.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        field (torch.Tensor): Per-voxel scalar field values.
        level (float): Isovalue at which to extract the surface. Default ``0.0``.

    Returns:
        vertices (torch.Tensor): Mesh vertex positions, shape ``(N, 3)``.
        faces (torch.Tensor): Triangle face indices.
        vertex_edge_keys (torch.Tensor): Edge keys used to deduplicate mesh
            vertices, dtype ``torch.int64``, shape ``(N, 3)``. Each row
            ``[batch_idx, voxel_a, voxel_b]`` identifies the grid edge on which
            the vertex was interpolated, where ``voxel_a`` and ``voxel_b`` are
            flat voxel indices of the two endpoint voxels (``voxel_a >=
            voxel_b``). This can be used to map mesh vertices back to the grid
            edges and voxels they originated from. ``batch_idx`` is always
            ``0`` for a single grid.

    Note:
        ``vertices`` are differentiable with respect to ``field``; see :func:`marching_cubes_batch`.

    .. seealso:: :func:`marching_cubes_batch`
    """
    field_jt = JaggedTensor(field)
    vertices, faces, keys = _marching_cubes(grid.data, field_jt._impl, field, level)
    return vertices.jdata, faces.jdata, keys.jdata


def dual_contour_batch(
    grid: GridBatch,
    field: JaggedTensor,
    level: float = 0.0,
    reduce: int = 1,
    adaptivity: float = 0.0,
) -> tuple[JaggedTensor, JaggedTensor, JaggedTensor]:
    """Extract a dual-contouring (DC + QEF) mesh from an SDF on a grid batch.

    Places one vertex per surface cell by minimizing a quadratic error function from the cell's edge
    zero-crossings and SDF-gradient normals (sharp-feature preserving), with optional cluster-collapse
    decimation. Requires a narrow-band SDF with a >= ~3-voxel band for a watertight result (e.g. from
    :func:`rebuild_narrow_band_batch`). CUDA only. Normals are mapped to world space, so they stay
    correct for anisotropic voxel sizes; vertex placement and the adaptivity flatness angle are
    evaluated in index space.

    Args:
        grid (GridBatch): The grid batch defining the sparse topology.
        field (JaggedTensor): Per-voxel signed distance values, finite as float32 and jagged like the grid's voxels (one value per voxel).
        level (float): Isovalue at which to extract the surface; must be finite as a float32 value. Default ``0.0``.
        reduce (int): Uniform ``F x F x F`` cluster-collapse decimation block size. ``reduce=1`` is full detail only when ``adaptivity == 0``; when ``adaptivity > 0`` it instead sets the coarse-block size for the adaptive collapse (default ``8`` when ``reduce == 1``). Must be ``>= 1``.
        adaptivity (float): Curvature-adaptive decimation in ``[0, 1.5]`` (``0`` = off; values outside the range raise). When ``> 0``, flat blocks are collapsed while features keep full detail, so the mesh is simplified even at ``reduce=1``.

    Returns:
        vertices (JaggedTensor): Mesh vertex positions, shape ``(B, -1, 3)``.
        faces (JaggedTensor): Triangle face indices, shape ``(B, -1, 3)``.
        normals (JaggedTensor): Per-vertex (normalized SDF gradient) normals, shape ``(B, -1, 3)``.

    .. seealso:: :func:`dual_contour_single`, :func:`marching_cubes_batch`
    """
    grid_data = grid.data
    result = _fvdb_cpp.dual_contour(grid_data, field._impl, level, reduce, adaptivity)
    return JaggedTensor(impl=result[0]), JaggedTensor(impl=result[1]), JaggedTensor(impl=result[2])


def dual_contour_single(
    grid: Grid,
    field: torch.Tensor,
    level: float = 0.0,
    reduce: int = 1,
    adaptivity: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract a dual-contouring (DC + QEF) mesh from an SDF on a single grid.

    CUDA only. Normals are mapped to world space, so they stay correct for anisotropic voxel sizes;
    vertex placement and the adaptivity flatness angle are evaluated in index space.

    Args:
        grid (Grid): The single grid defining the sparse topology.
        field (torch.Tensor): Per-voxel signed distance values, finite as float32, shape ``(num_voxels,)`` or ``(num_voxels, 1)``.
        level (float): Isovalue at which to extract the surface; must be finite as a float32 value. Default ``0.0``.
        reduce (int): Uniform ``F x F x F`` cluster-collapse decimation block size. ``reduce=1`` is full detail only when ``adaptivity == 0``; when ``adaptivity > 0`` it instead sets the coarse-block size for the adaptive collapse (default ``8`` when ``reduce == 1``). Must be ``>= 1``.
        adaptivity (float): Curvature-adaptive decimation in ``[0, 1.5]`` (``0`` = off; values outside the range raise). When ``> 0``, flat blocks are collapsed while features keep full detail, so the mesh is simplified even at ``reduce=1``.

    Returns:
        vertices (torch.Tensor): Vertex positions, shape ``(V, 3)``.
        faces (torch.Tensor): Triangle face indices, shape ``(T, 3)``.
        normals (torch.Tensor): Per-vertex (normalized SDF gradient) normals, shape ``(V, 3)``.

    .. seealso:: :func:`dual_contour_batch`, :func:`marching_cubes_single`
    """
    grid_data = grid.data
    field_jt = JaggedTensor(field)
    result = _fvdb_cpp.dual_contour(grid_data, field_jt._impl, level, reduce, adaptivity)
    return result[0].jdata, result[1].jdata, result[2].jdata


def integrate_tsdf_batch(
    grid: GridBatch,
    truncation_distance: float,
    projection_matrices: torch.Tensor,
    cam_to_world_matrices: torch.Tensor,
    tsdf: JaggedTensor,
    weights: JaggedTensor,
    depth_images: torch.Tensor,
    weight_images: torch.Tensor | None = None,
) -> tuple[GridBatch, JaggedTensor, JaggedTensor]:
    """Integrate depth images into a TSDF volume for a grid batch.

    Args:
        grid (GridBatch): The grid batch defining the TSDF topology.
        truncation_distance (float): TSDF truncation distance.
        projection_matrices (torch.Tensor): Camera projection matrices.
        cam_to_world_matrices (torch.Tensor): Camera-to-world transform matrices.
        tsdf (JaggedTensor): Current TSDF values.
        weights (JaggedTensor): Current integration weights.
        depth_images (torch.Tensor): Depth images to integrate.
        weight_images (torch.Tensor | None): Optional per-pixel weight images.

    Returns:
        updated_grid (GridBatch): The updated grid batch.
        updated_tsdf (JaggedTensor): Updated TSDF values.
        updated_weights (JaggedTensor): Updated integration weights.

    .. seealso:: :func:`integrate_tsdf_single`
    """
    from ..grid_batch import GridBatch as GB

    grid_data = grid.data
    rg, rt, rw = _fvdb_cpp.integrate_tsdf(
        grid_data,
        truncation_distance,
        projection_matrices,
        cam_to_world_matrices,
        tsdf._impl,
        weights._impl,
        depth_images,
        weight_images,
    )
    return GB(data=rg), JaggedTensor(impl=rt), JaggedTensor(impl=rw)


def integrate_tsdf_single(
    grid: Grid,
    truncation_distance: float,
    projection_matrices: torch.Tensor,
    cam_to_world_matrices: torch.Tensor,
    tsdf: torch.Tensor,
    weights: torch.Tensor,
    depth_images: torch.Tensor,
    weight_images: torch.Tensor | None = None,
) -> tuple[Grid, torch.Tensor, torch.Tensor]:
    """Integrate depth images into a TSDF volume for a single grid.

    Args:
        grid (Grid): The single grid defining the TSDF topology.
        truncation_distance (float): TSDF truncation distance.
        projection_matrices (torch.Tensor): Camera projection matrices.
        cam_to_world_matrices (torch.Tensor): Camera-to-world transform matrices.
        tsdf (torch.Tensor): Current TSDF values.
        weights (torch.Tensor): Current integration weights.
        depth_images (torch.Tensor): Depth images to integrate.
        weight_images (torch.Tensor | None): Optional per-pixel weight images.

    Returns:
        updated_grid (Grid): The updated grid.
        updated_tsdf (torch.Tensor): Updated TSDF values.
        updated_weights (torch.Tensor): Updated integration weights.

    .. seealso:: :func:`integrate_tsdf_batch`
    """
    from ..grid import Grid as G

    grid_data = grid.data
    tsdf_jt = JaggedTensor(tsdf)
    weights_jt = JaggedTensor(weights)
    rg, rt, rw = _fvdb_cpp.integrate_tsdf(
        grid_data,
        truncation_distance,
        projection_matrices,
        cam_to_world_matrices,
        tsdf_jt._impl,
        weights_jt._impl,
        depth_images,
        weight_images,
    )
    return G(data=rg), rt.jdata, rw.jdata


def integrate_tsdf_with_features_batch(
    grid: GridBatch,
    truncation_distance: float,
    projection_matrices: torch.Tensor,
    cam_to_world_matrices: torch.Tensor,
    tsdf: JaggedTensor,
    features: JaggedTensor,
    weights: JaggedTensor,
    depth_images: torch.Tensor,
    feature_images: torch.Tensor,
    weight_images: torch.Tensor | None = None,
) -> tuple[GridBatch, JaggedTensor, JaggedTensor, JaggedTensor]:
    """Integrate depth and feature images into a TSDF volume with features for a grid batch.

    Args:
        grid (GridBatch): The grid batch defining the TSDF topology.
        truncation_distance (float): TSDF truncation distance.
        projection_matrices (torch.Tensor): Camera projection matrices.
        cam_to_world_matrices (torch.Tensor): Camera-to-world transform matrices.
        tsdf (JaggedTensor): Current TSDF values.
        features (JaggedTensor): Current per-voxel features.
        weights (JaggedTensor): Current integration weights.
        depth_images (torch.Tensor): Depth images to integrate.
        feature_images (torch.Tensor): Feature images to integrate.
        weight_images (torch.Tensor | None): Optional per-pixel weight images.

    Returns:
        updated_grid (GridBatch): The updated grid batch.
        updated_tsdf (JaggedTensor): Updated TSDF values.
        updated_weights (JaggedTensor): Updated integration weights.
        updated_features (JaggedTensor): Updated per-voxel features.

    .. seealso:: :func:`integrate_tsdf_with_features_single`
    """
    from ..grid_batch import GridBatch as GB

    grid_data = grid.data
    rg, rt, rw, rf = _fvdb_cpp.integrate_tsdf_with_features(
        grid_data,
        truncation_distance,
        projection_matrices,
        cam_to_world_matrices,
        tsdf._impl,
        features._impl,
        weights._impl,
        depth_images,
        feature_images,
        weight_images,
    )
    return GB(data=rg), JaggedTensor(impl=rt), JaggedTensor(impl=rw), JaggedTensor(impl=rf)


def integrate_tsdf_with_features_single(
    grid: Grid,
    truncation_distance: float,
    projection_matrices: torch.Tensor,
    cam_to_world_matrices: torch.Tensor,
    tsdf: torch.Tensor,
    features: torch.Tensor,
    weights: torch.Tensor,
    depth_images: torch.Tensor,
    feature_images: torch.Tensor,
    weight_images: torch.Tensor | None = None,
) -> tuple[Grid, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate depth and feature images into a TSDF volume with features for a single grid.

    Args:
        grid (Grid): The single grid defining the TSDF topology.
        truncation_distance (float): TSDF truncation distance.
        projection_matrices (torch.Tensor): Camera projection matrices.
        cam_to_world_matrices (torch.Tensor): Camera-to-world transform matrices.
        tsdf (torch.Tensor): Current TSDF values.
        features (torch.Tensor): Current per-voxel features.
        weights (torch.Tensor): Current integration weights.
        depth_images (torch.Tensor): Depth images to integrate.
        feature_images (torch.Tensor): Feature images to integrate.
        weight_images (torch.Tensor | None): Optional per-pixel weight images.

    Returns:
        updated_grid (Grid): The updated grid.
        updated_tsdf (torch.Tensor): Updated TSDF values.
        updated_weights (torch.Tensor): Updated integration weights.
        updated_features (torch.Tensor): Updated per-voxel features.

    .. seealso:: :func:`integrate_tsdf_with_features_batch`
    """
    from ..grid import Grid as G

    grid_data = grid.data
    tsdf_jt = JaggedTensor(tsdf)
    features_jt = JaggedTensor(features)
    weights_jt = JaggedTensor(weights)
    rg, rt, rw, rf = _fvdb_cpp.integrate_tsdf_with_features(
        grid_data,
        truncation_distance,
        projection_matrices,
        cam_to_world_matrices,
        tsdf_jt._impl,
        features_jt._impl,
        weights_jt._impl,
        depth_images,
        feature_images,
        weight_images,
    )
    return G(data=rg), rt.jdata, rw.jdata, rf.jdata
