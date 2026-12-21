// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_OPS_MARCHINGCUBESFAST_H
#define FVDB_DETAIL_OPS_MARCHINGCUBESFAST_H

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>

#include <torch/types.h>

#include <vector>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Sparse-compact, packed-key marching-cubes for fp32/fp16 CUDA.
///
/// This is the variant that `marchingCubes` dispatches to by default
/// for CUDA inputs; `marchingCubesLegacy` is the fallback for
/// unsupported dtype / device combinations and for batches beyond the
/// packed-key limits (8 grids, 2^30 voxels).
///
/// The main differences vs `marchingCubesLegacy` are:
///
///   - **Surface-voxel compaction**: a classify pass runs one thread per
///     active voxel through the batch's cached VoxelBlockManagers and
///     writes a one-byte `nVerts` count per active voxel, followed by a
///     prefix-summed offset table; the emit pass iterates only the
///     surface voxels, decoding their coordinates through the VBM.
///     Work and memory scale with active voxels, not leaf slots, so
///     sparse leaves cost no more than dense ones.
///   - **Packed-key dedup**: each triangle vertex is emitted as a
///     single packed int64 key `(batchIdx, vid0, vid1)` and deduped
///     via 1-D `torch::unique`, replacing the legacy's 3-column
///     `[nTri*3, 3]` int64 tensor + `torch::unique_dim`. Cuts the
///     dedup-input footprint ~3x and halves the internal sort temps.
///   - **fp16 fast path**: the classify and emit kernels are
///     templated on the input scalar type so fp16 inputs are loaded
///     and cast to fp32 in-register (single `F2F.F32.F16` per load),
///     avoiding the 2x transient fp32 buffer a naive
///     `sdf.to(kFloat32)` would allocate.
///
/// Packing layout (64-bit signed key; bit 63 stays clear so keys sort in
/// batch order):
///
///     key = (batchIdx & 0x7) << 60                // 3 bits, up to 8 grids
///         | (vid0     & 0x3FFFFFFF) << 30         // 30 bits, up to 2^30 voxels
///         | (vid1     & 0x3FFFFFFF)               // 30 bits
///
/// Dtype / device coverage:
///   - float32 CUDA: native fast path for batches of up to 8 grids and
///     2^30 voxels. Larger batches go to `marchingCubesLegacy`.
///   - float16 CUDA: as described above; only the final `retVertices`
///     tensor (`[nV, 3]` floats, orders of magnitude smaller than the
///     SDF) is downcast to fp16 to preserve the public output-dtype
///     contract.
///   - float64 or CPU: forwarded to `marchingCubesLegacy`, which is
///     fully templated and handles every floating-point dtype.
std::vector<JaggedTensor>
marchingCubesFast(const GridBatchData &batchHdl, const JaggedTensor &field, double level);

} // namespace ops
} // namespace detail
} // namespace fvdb

#endif // FVDB_DETAIL_OPS_MARCHINGCUBESFAST_H
