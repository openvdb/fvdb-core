// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_UTILS_JAGGEDGRIDCHECKS_H
#define FVDB_DETAIL_UTILS_JAGGEDGRIDCHECKS_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

namespace fvdb {
namespace detail {

/// @brief Check that a per-voxel field splits its rows between grids exactly as @p grid does.
///
/// Callers check the total row count and the number of lists first; this checks the per-grid
/// split. With one grid a matching total already implies it. A field built from the grid
/// (GridBatch.jagged_like, or the output of an op that returns the grid's offsets) shares the
/// grid's offsets tensor, so it passes without device work. Only a field whose offsets are a
/// separate tensor, such as one assembled from a list of tensors, is compared on the device,
/// which costs one host-device synchronization.
///
/// @throws c10::ValueError if the per-grid row counts differ.
inline void
checkFieldMatchesGridSplit(const GridBatchData &grid, const JaggedTensor &field) {
    if (grid.batchSize() <= 1) {
        return;
    }
    const torch::Tensor &fieldOffsets = field.joffsets();
    const torch::Tensor &gridOffsets  = grid.voxelOffsets();
    if (fieldOffsets.is_same(gridOffsets)) {
        return;
    }
    TORCH_CHECK_VALUE(fieldOffsets.numel() == gridOffsets.numel() &&
                          torch::equal(fieldOffsets, gridOffsets),
                      "field must have one row per voxel of each grid in the batch");
}

} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_UTILS_JAGGEDGRIDCHECKS_H
