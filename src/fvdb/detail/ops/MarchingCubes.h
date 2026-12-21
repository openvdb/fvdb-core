// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_MARCHINGCUBES_H
#define FVDB_DETAIL_OPS_MARCHINGCUBES_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

#include <vector>

namespace fvdb {
namespace detail {
namespace ops {

std::vector<JaggedTensor>
marchingCubes(const GridBatchData &batchHdl, const JaggedTensor &field, double level);

/// @brief Field gradient of the vertices marchingCubes returns, given their gradient.
///
/// CUDA only. One thread per vertex decodes the endpoint voxels of its edge key through the
/// batch's VoxelBlockManagers and adds dv/df_a and dv/df_b, contracted with @p gradVertices, into
/// the result with atomics (so the summation order, and with it the last bits of the result, varies
/// between runs). The edge p_b - p_a is (ijk_b - ijk_a) * voxelSize, exact. Vertices the forward
/// snapped to a voxel centre get no gradient. Edge keys must come from marchingCubes on
/// @p batchHdl, and @p field and @p level must be the forward's: device-side asserts check that
/// each key's indices lie in its grid, name the two ends of a cube edge, and (unless snapped)
/// straddle the level.
///
/// @param batchHdl      The grid batch marchingCubes ran on.
/// @param field         The field marchingCubes ran on: one value per voxel of @p batchHdl, any
///                      shape with that many elements, float16, float32 or float64.
/// @param edgeKeys      The vertex edge keys marchingCubes returned (int64, (V, 3)).
/// @param gradVertices  Gradient of the vertices, (V, 3), in the field's dtype.
/// @param level         The level marchingCubes ran at.
/// @return The field gradient, shape (field.numel(),), in the field's dtype.
torch::Tensor marchingCubesBackward(const GridBatchData &batchHdl,
                                    const torch::Tensor &field,
                                    const torch::Tensor &edgeKeys,
                                    const torch::Tensor &gradVertices,
                                    double level);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_MARCHINGCUBES_H
