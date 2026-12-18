// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file GatherScatterDefault.h
/// @brief Default gather-scatter sparse convolution op.
///
/// Compacts a dense kernel_map into per-offset CSR segments and executes:
///   1. Single gather into a contiguous [totalPairs, C_in] buffer
///   2. Per-offset torch::mm over sliced buffer segments
///   3. Single scatter-add from [totalPairs, C_out] into output
///
/// Only active (voxel, kernel_offset) pairs are gathered and computed on,
/// eliminating zero-padding waste present in the dense kernel map.
///
/// Supports CPU and CUDA.  Dispatches via the dispatch table framework
/// for device type and scalar type (float32, float64).
///
/// Forward, backward, transposed forward, and transposed backward are all
/// supported through separate entry points.  The transposed variants differ
/// only in the topology (probe formula); the GEMM structure is identical.
#ifndef FVDB_DETAIL_OPS_CONVOLUTION_GATHERSCATTERDEFAULT_H
#define FVDB_DETAIL_OPS_CONVOLUTION_GATHERSCATTERDEFAULT_H

#include <fvdb/GridBatchData.h>

#include <nanovdb/NanoVDB.h>

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Selects forward vs transposed convolution topology.
enum class ConvDirection { Forward, Transposed };

/// @brief Compacted CSR topology for gather-scatter sparse convolution.
///
/// For each kernel offset k (0 .. kernelVolume-1), stores the list of active
/// (feature_voxel, output_voxel) pairs as contiguous segments in flat arrays.
///
/// Layout:
///   - @c gatherIndices[offsets[k] .. offsets[k+1])  = feature voxel flat indices
///   - @c scatterIndices[offsets[k] .. offsets[k+1]) = output voxel flat indices
///
/// Built once and reused across multiple convolutions on the same grid pair.
///
/// @note @c direction is validated by the public forward/transposed entry
/// points. The execution kernels consume these already-oriented index arrays;
/// they do not apply geometry or swap the arrays again.
///
/// @note Voxel indices and per-offset pair counts are stored as int32 for
/// memory efficiency.  Each grid in the batch must have
/// fewer than 2^31 total voxels; the topology builders enforce this at
/// construction time.
struct GatherScatterDefaultTopology {
    /// @brief Feature-side flat voxel indices, shape [totalPairs], int32, on device.
    torch::Tensor gatherIndices;
    /// @brief Output-side flat voxel indices, shape [totalPairs], int32, on device.
    torch::Tensor scatterIndices;

    /// @brief Segment boundaries per kernel offset.
    ///
    /// @c offsets[k] to @c offsets[k+1] delimit the pairs for offset k.
    /// Shape [kernelVolume + 1], int64, stored on host (small, iterated for
    /// buffer slicing).
    torch::Tensor offsets;

    int64_t featureTotalVoxels; ///< Total voxels in the feature grid.
    int64_t outputTotalVoxels;  ///< Total voxels in the output grid.
    int64_t kernelVolume;       ///< Product of kernel spatial dimensions (k0 * k1 * k2).
    int64_t totalPairs;         ///< Total active (feature, output) voxel pairs across all offsets.

    nanovdb::Coord kernelSize;  ///< Spatial kernel dimensions [k0, k1, k2].
    nanovdb::Coord stride;      ///< Convolution stride [s0, s1, s2].

    ConvDirection direction;    ///< Whether this topology is for forward or transposed convolution.
};

/// @brief Return the constant-time execution view of the reversed rulebook.
///
/// The returned topology aliases all tensors in @p topology. Gather and scatter
/// indices and their corresponding cardinalities are swapped, the direction is
/// flipped, and tap-grouped offsets and convolution geometry are unchanged.
/// No tensor data is copied or rebuilt.
GatherScatterDefaultTopology
reverseGatherScatterDefaultTopology(GatherScatterDefaultTopology const &topology);

/// @brief Validate a topology against its normalized fine/coarse grid domains.
///
/// This explicit test/debug utility checks tensor metadata, index ranges,
/// tap-grouped offsets, uniqueness, and equality with the complete canonical
/// fine/coarse relation. It is intentionally not called from production execution.
/// @param fine_grid Fine-lattice domain, independent of execution direction.
/// @param coarse_grid Coarse-lattice domain, independent of execution direction.
/// @param topology Execution-oriented topology to validate.
void validateGatherScatterDefaultTopology(GridBatchData const &fine_grid,
                                          GridBatchData const &coarse_grid,
                                          GatherScatterDefaultTopology const &topology);

/// @brief Build a compacted forward topology by two-pass counting: on CUDA, atomic-free
/// (per-warp tap counts and a scan; each tap's pairs in output voxel order) unless that count
/// table would exceed its memory budget; otherwise, and on CPU, with per-tap atomic counters.
/// @param feature_grid  Grid batch containing the input feature voxels.
/// @param output_grid   Grid batch containing the output voxels.
/// @param kernel_size   Spatial kernel dimensions [k0, k1, k2].
/// @param stride        Convolution stride [s0, s1, s2].
/// @return Topology with direction=Forward.
GatherScatterDefaultTopology
gatherScatterDefaultSparseConvTopology(GridBatchData const &feature_grid,
                                       GridBatchData const &output_grid,
                                       nanovdb::Coord kernel_size,
                                       nanovdb::Coord stride);

/// @brief Build a compacted transposed topology by two-pass counting: on CUDA, atomic-free
/// (per-warp tap counts and a scan; each tap's pairs in output voxel order) unless that count
/// table would exceed its memory budget; otherwise, and on CPU, with per-tap atomic counters.
/// @param feature_grid  Grid batch containing the input feature voxels.
/// @param output_grid   Grid batch containing the output voxels.
/// @param kernel_size   Spatial kernel dimensions [k0, k1, k2].
/// @param stride        Convolution stride [s0, s1, s2].
/// @return Topology with direction=Transposed.
GatherScatterDefaultTopology
gatherScatterDefaultSparseConvTransposeTopology(GridBatchData const &feature_grid,
                                                GridBatchData const &output_grid,
                                                nanovdb::Coord kernel_size,
                                                nanovdb::Coord stride);

/// @brief Forward pass of sparse convolution.
/// @param features  Input features, shape [featureTotalVoxels, C_in].
/// @param weights   Kernel weights, shape [C_out, C_in, k0, k1, k2].
/// @param topo      Precomputed compacted topology (direction=Forward).
/// @return          Output features, shape [outputTotalVoxels, C_out].
torch::Tensor gatherScatterDefaultSparseConv(torch::Tensor features,
                                             torch::Tensor weights,
                                             GatherScatterDefaultTopology const &topo);

/// @brief Backward pass of forward sparse convolution.
/// @param grad_output  Gradient w.r.t. the convolution output.
/// @param features     Input features used in the forward pass.
/// @param weights      Kernel weights used in the forward pass.
/// @param topo         Precomputed compacted topology (direction=Forward).
/// @return Tuple of (grad_features, grad_weights).
std::tuple<torch::Tensor, torch::Tensor>
gatherScatterDefaultSparseConvBackward(torch::Tensor grad_output,
                                       torch::Tensor features,
                                       torch::Tensor weights,
                                       GatherScatterDefaultTopology const &topo);

/// @brief Forward pass of transposed sparse convolution.
/// @param features  Input features, shape [featureTotalVoxels, C_in].
/// @param weights   Kernel weights, shape [C_out, C_in, k0, k1, k2].
/// @param topo      Precomputed compacted topology (direction=Transposed).
/// @return          Output features, shape [outputTotalVoxels, C_out].
torch::Tensor gatherScatterDefaultSparseConvTranspose(torch::Tensor features,
                                                      torch::Tensor weights,
                                                      GatherScatterDefaultTopology const &topo);

/// @brief Backward pass of transposed sparse convolution.
/// @param grad_output  Gradient w.r.t. the transposed convolution output.
/// @param features     Input features used in the forward pass.
/// @param weights      Kernel weights used in the forward pass.
/// @param topo         Precomputed compacted topology (direction=Transposed).
/// @return Tuple of (grad_features, grad_weights).
std::tuple<torch::Tensor, torch::Tensor>
gatherScatterDefaultSparseConvTransposeBackward(torch::Tensor grad_output,
                                                torch::Tensor features,
                                                torch::Tensor weights,
                                                GatherScatterDefaultTopology const &topo);

/// Choices that are otherwise made from the grids and the device, forced so tests and benchmarks
/// can reach every code path. Unset fields leave the heuristics in charge. For tests and
/// benchmarks only.
struct GatherScatterDefaultTestOverrides {
    /// Walk the topology build's output voxels through the VoxelBlockManager (CUDA only; the
    /// default there) instead of the leaf scan.
    std::optional<bool> vbmIteration;
    /// Largest per-warp count table, in bytes, the VoxelBlockManager builder may allocate; above
    /// it the build uses the two-pass builder on the VBM (per-tap atomic counters). 0 forces that
    /// fallback for any non-empty output grid.
    std::optional<int64_t> vbmCountTableBudgetBytes;
};
void setGatherScatterDefaultTestOverrides(GatherScatterDefaultTestOverrides const &overrides);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_CONVOLUTION_GATHERSCATTERDEFAULT_H
