// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_DUALCONTOUR_H
#define FVDB_DETAIL_OPS_DUALCONTOUR_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

#include <tuple>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Dual-contour (DC + QEF) mesh an OnIndex grid carrying a narrow-band signed distance
/// field.
///
/// For each cube cell whose 8 corners are all active and whose corner signs straddle @p level,
/// places one vertex by minimising a quadratic error function built from the 12 edge zero-crossings
/// and their interpolated SDF-gradient normals (regularised toward the crossing centroid, clamped
/// to the cell). One quad per bipolar minimal grid edge joins the 4 surrounding cells; quads are
/// triangulated and oriented outward by the SDF gradient. Optional cluster-collapse decimation
/// (@p reduce / @p adaptivity) contracts the connectivity onto fewer vertices.
/// Requires a >= ~3-voxel band for a watertight result.
///
/// The grids of the batch are meshed together in chunks of consecutive grids of up to 2^22 active
/// voxels (a single grid larger than that forms its own chunk), so the host synchronizations and
/// kernel launches are a small constant per chunk rather than per grid, plus one sync per call to
/// validate the field. Each grid's output is the same as meshing that grid alone: bitwise without
/// decimation; with decimation, clusters never span grids, and only the order of the double-atomic
/// cluster sums differs (the last bits of the decimated vertex positions, and so possibly the
/// winding of a near-degenerate triangle; which triangles are emitted does not vary).
///
/// @note The QEF places each vertex in index space, clamped to its cell (or, when decimating, to
/// its
///       cluster's cell or block), and the adaptive flatness angle is measured in index space; both
///       are approximate for anisotropic voxel sizes. The reference normals (the gradient, or a
///       cluster's summed crossing normals) are mapped to world space by the inverse transpose of
///       each grid's index-to-world transform before they orient the triangles and become the
///       emitted normals, so those stay correct for anisotropic voxel sizes.
///
/// @param batchHdl    Grid batch defining the sparse topology.
/// @param field       Per-voxel signed field: a floating-point JaggedTensor of shape [B, -1]
///                    (jdata (N,) or (N, 1)), finite as float32, whose offsets match the grid's
///                    voxel offsets.
/// @param level       Isovalue of the surface to extract; must be finite as a float32.
/// @param reduce      Uniform F x F x F cluster-collapse decimation block size. reduce=1 is full
///                    resolution only when adaptivity==0; when adaptivity>0 it instead sets the
///                    coarse-block size for the adaptive collapse (defaulting to 8 when reduce==1).
///                    Must be >= 1.
/// @param adaptivity  Curvature-adaptive decimation in [0, 1.5] (0 = off; values outside the range,
///                    or NaN, throw). When >0, flat blocks are collapsed while features keep full
///                    detail -- so the mesh is simplified even at reduce=1.
/// @return A (vertices, faces, normals) tuple, each jagged over the grid batch: vertices and
///         normals are float32 JaggedTensors of shape [B, -1, 3] and faces is an int64 JaggedTensor
///         of shape [B, -1, 3]. faces holds grid-local triangle vertex indices; normals is the
///         normalized SDF gradient at each vertex.
std::tuple<JaggedTensor, JaggedTensor, JaggedTensor> dualContour(const GridBatchData &batchHdl,
                                                                 const JaggedTensor &field,
                                                                 double level,
                                                                 int reduce,
                                                                 double adaptivity);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_DUALCONTOUR_H
