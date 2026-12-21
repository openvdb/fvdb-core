// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_SAMPLEPOINTSGRAD_H
#define FVDB_DETAIL_OPS_SAMPLEPOINTSGRAD_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Gradient with respect to the query points of sum_c pointWeights[p, c] * s_c(x_p), where
/// s is the trilinear interpolation of @p gridData at x_p (as sampleTrilinear computes it).
///
/// This is the point gradient of both trilinear ops. For sampling, @p gridData is the voxel data
/// and @p pointWeights the gradient of the sampled values; for splatting, @p gridData is the
/// gradient of the splatted grid and @p pointWeights the splatted point data. One thread per
/// point reads the same eight corners as the forward and contracts them over channels in
/// registers, so no per-channel spatial gradient is materialised. Inactive corners contribute
/// nothing, as in the forward.
///
/// @param batchHdl      The grid batch.
/// @param points        World-space points, [B*M, 3] jagged.
/// @param gridData      Per-voxel values, [N, *], in the points' dtype.
/// @param pointWeights  Per-point weights with the trailing shape of @p gridData, [B*M, *], in the
///                      points' dtype.
/// @return The world-space gradient with respect to the points, [B*M, 3], in the points' dtype.
torch::Tensor sampleTrilinearPointsGrad(const GridBatchData &batchHdl,
                                        const JaggedTensor &points,
                                        const torch::Tensor &gridData,
                                        const torch::Tensor &pointWeights);

/// @brief As sampleTrilinearPointsGrad, for the 27-point Bezier stencil of sampleBezier and
/// splatBezier.
torch::Tensor sampleBezierPointsGrad(const GridBatchData &batchHdl,
                                     const JaggedTensor &points,
                                     const torch::Tensor &gridData,
                                     const torch::Tensor &pointWeights);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_SAMPLEPOINTSGRAD_H
