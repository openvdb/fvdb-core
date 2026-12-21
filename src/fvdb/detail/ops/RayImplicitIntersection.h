// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_RAYIMPLICITINTERSECTION_H
#define FVDB_DETAIL_OPS_RAYIMPLICITINTERSECTION_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

#include <tuple>

namespace fvdb {
namespace detail {
namespace ops {

JaggedTensor rayImplicitIntersection(const GridBatchData &batchHdl,
                                     const JaggedTensor &rayOrigins,
                                     const JaggedTensor &rayDirections,
                                     const JaggedTensor &gridScalars,
                                     float eps);

/// @brief rayImplicitIntersection plus what its backward needs: for each ray, the batch-wide
/// indices into @p gridScalars of the two voxels bracketing a contiguous hit, [R, 2] int64, and
/// their sample times along the ray, [R, 2] in the opmath type of the rays (float for half). Rays
/// without a contiguous hit (no hit, or a hit snapped to bracket-entry time) have indices -1.
std::tuple<JaggedTensor, torch::Tensor, torch::Tensor>
rayImplicitIntersectionWithHits(const GridBatchData &batchHdl,
                                const JaggedTensor &rayOrigins,
                                const JaggedTensor &rayDirections,
                                const JaggedTensor &gridScalars,
                                float eps);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_RAYIMPLICITINTERSECTION_H
