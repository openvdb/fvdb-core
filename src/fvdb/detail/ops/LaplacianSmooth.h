// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_LAPLACIANSMOOTH_H
#define FVDB_DETAIL_OPS_LAPLACIANSMOOTH_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

#include <cstdint>
#include <optional>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Umbrella-Laplacian smoothing schedule. Mirrored by the Python ``fvdb.SmoothingMode``
///        enum (matching member names).
enum class SmoothingMode : int32_t {
    MEAN_CURVATURE = 0, ///< One pass of weight 1.0 per iteration. On a signed distance field the
                        ///< umbrella Laplacian approximates mean-curvature flow.
    TAUBIN = 1,         ///< Volume-preserving Taubin smoothing: passes of weight 0.5 then -0.53 per
                        ///< iteration.
};

/// @brief Smooth a per-voxel field with the 6-neighbour umbrella Laplacian.
///
/// Each pass replaces every voxel's value with
///     out = (1 - weight) * in + weight * (mean of the 6 face-neighbour values),
/// reading the pre-pass field (Jacobi update), for every channel independently; at weight 1 this
/// is exactly the neighbour mean. The grid topology is unchanged and the result has the same
/// per-voxel ordering and shape as @p field. The result carries no autograd history; the Python
/// wrappers differentiate it by running this op on the incoming gradient (the operator is affine
/// with a symmetric Jacobian), with zero boundary values when boundary values were given and zero
/// flux otherwise.
///
/// Synchronization: none for a single grid or for a batch field that shares the grid's offsets
/// tensor, given host boundary values. A field shares it when built with GridBatch.jagged_like, or
/// when it comes from such a field (this op and reinitializeSdf return their input field's
/// offsets). A batch field with its own offsets tensor costs one synchronization to check its
/// per-grid split, and device boundary values cost one to validate.
///
/// @param batchHdl        Grid batch defining the sparse topology.
/// @param field           Per-voxel field with shape (N,) or (N, C), N == totalVoxels, float32 or
///                        float64, split between grids exactly as @p batchHdl is (ValueError
///                        otherwise).
/// @param iterations      Number of smoothing iterations (>= 0; 0 returns a copy). A Taubin
///                        iteration is two passes.
/// @param smoothingMode   Which umbrella-Laplacian schedule each iteration applies.
/// @param boundaryValues  How an inactive face neighbour is read. std::nullopt: as the centre
///                        voxel's own value (zero flux; the face contributes nothing). Otherwise a
///                        1-D floating-point tensor, on the host or the field's device, of one
///                        non-negative value b per grid: the face reads as -b beside a negative
///                        centre value and +b otherwise (sign continuation, for signed fields such
///                        as a narrow-band SDF with b = band * voxel size).
/// @return A new JaggedTensor with the same offsets and ordering as @p field (0 iterations returns
///         a copy).
JaggedTensor laplacianSmooth(const GridBatchData &batchHdl,
                             const JaggedTensor &field,
                             int iterations,
                             SmoothingMode smoothingMode,
                             const std::optional<torch::Tensor> &boundaryValues);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_LAPLACIANSMOOTH_H
