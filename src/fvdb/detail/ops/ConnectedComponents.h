// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_CONNECTEDCOMPONENTS_H
#define FVDB_DETAIL_OPS_CONNECTEDCOMPONENTS_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

#include <optional>
#include <tuple>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Label the 6-connected components of each grid's active voxels, or of the voxels a mask
///        selects.
///
/// Two voxels are in the same component iff a path of selected voxels joins them, each step
/// between face neighbours. Grids are labeled independently: each grid's labels are dense ids in
/// [0, count), numbered in the order of each component's first voxel (its lowest voxel index).
///
/// On CUDA this runs NanoVDB's ConnectedComponents (nanovdb/tools/cuda/ConnectedComponents.cuh)
/// once per grid, each run ending in a stream synchronization. On the CPU it is a union-find.
/// A mask first prunes the batch to the selected voxels, then labels the pruned batch and
/// renumbers its labels in the source batch's voxel order.
///
/// Raises ValueError (via TORCH_CHECK_VALUE) if a grid has a voxel coordinate within one leaf
/// (8 voxels) of INT32_MAX, where a +1 neighbour step would wrap around index space.
///
/// @param batchHdl Grid batch whose voxels are labeled.
/// @param mask     Optional boolean JaggedTensor, one entry per voxel, split between grids exactly
///                 as @p batchHdl is. std::nullopt selects every voxel.
/// @return { labels, counts }: labels is an int64 JaggedTensor of shape (N,) with the batch's
///         offsets, holding each selected voxel's component id within its grid and -1 for every
///         voxel the mask leaves out; counts is an int64 CPU tensor of shape (batchSize,) holding
///         each grid's number of components.
std::tuple<JaggedTensor, torch::Tensor>
connectedComponents(const GridBatchData &batchHdl, const std::optional<JaggedTensor> &mask);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_CONNECTEDCOMPONENTS_H
