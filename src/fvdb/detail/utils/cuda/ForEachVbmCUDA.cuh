// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#ifndef FVDB_DETAIL_UTILS_CUDA_FOREACHVBMCUDA_CUH
#define FVDB_DETAIL_UTILS_CUDA_FOREACHVBMCUDA_CUH

#include <fvdb/GridBatchData.h>
#include <fvdb/detail/VbmCache.h>

#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <limits>
#include <utility>

namespace fvdb {

namespace _private {

constexpr int kVbmForEachBlockDim    = 256;
constexpr int kVbmBlocksPerCudaBlock = kVbmForEachBlockDim / detail::VbmCache::kBlockWidth;
static_assert(kVbmForEachBlockDim % detail::VbmCache::kBlockWidth == 0,
              "each CUDA block must cover whole VBM blocks");

/// Decode slot @p slot of batch-wide VBM block @p vb: the block's grid through the batch view's
/// lastGridAtOrBefore (a warp-uniform binary search over the grids' block bases), then the voxel's
/// (leafIndex, voxelOffset) in registers via the VoxelBlockManager's rank+select inverse-map
/// decode. Returns false for a slot past its grid's last voxel (a grid's partial last block, or a
/// block between grids, which maps to UnusedGridIndex or past a grid's voxels) and then leaves
/// gridIdx, ijk and featureIdx unwritten; otherwise sets them, featureIdx being the batch-wide
/// linear voxel index.
__device__ __forceinline__ bool
decodeBatchVbmVoxel(const detail::BatchVbmView &view,
                    const detail::BatchVbmLayout &layout,
                    uint64_t vb,
                    int slot,
                    uint32_t &gridIdx,
                    nanovdb::Coord &ijk,
                    int64_t &featureIdx) {
    using VbmCache = detail::VbmCache;
    using VbmT     = nanovdb::tools::cuda::VoxelBlockManager<VbmCache::kLog2BlockWidth>;

    // Blocks between grids map to the grid before them and fall past its voxels below
    const uint32_t bi = view.lastGridAtOrBefore(vb);
    if (bi == detail::BatchVbmView::UnusedGridIndex) {
        return false;
    }
    const uint64_t b = vb - view.blockBase(bi);          // VBM block within the grid
    const uint64_t i = b * VbmCache::kBlockWidth + slot; // 0-based voxel in the grid
    if (i >= view.voxelCount(bi)) {
        return false;
    }
    const nanovdb::OnIndexGrid *grid = layout.acc.grid(bi);
    uint32_t leafIndex;
    uint16_t voxelOffset;
    VbmT::decodeInverseMap(grid,
                           view.firstLeafID()[vb],
                           view.jumpMap() + vb * VbmCache::kJumpMapWordCount,
                           1 + b * VbmCache::kBlockWidth,
                           slot,
                           leafIndex,
                           voxelOffset);
    if (leafIndex == VbmT::UnusedLeafIndex) {
        return false; // defensive; i < voxelCount makes this unreachable
    }
    const auto &leaf = grid->tree().template getFirstNode<0>()[leafIndex];
    gridIdx          = bi;
    ijk              = leaf.offsetToGlobalCoord(voxelOffset);
    // Sequential OnIndex invariant: the decoded voxel's value index equals its slot (i + 1), so
    // the batch-wide feature index matches the leaf scan's baseOffset + getValue - 1.
    featureIdx = layout.voxelOffsets[bi] + int64_t(i);
    return true;
}

/// Grid-stride loop over every active voxel of a batch, shared by the VBM iteration kernels. Each
/// group of kBlockWidth threads takes one VBM block of the batch, and each thread decodes one
/// voxel (decodeBatchVbmVoxel) and calls visit(gridIdx, ijk, featureIdx). Kernels using it launch
/// at kVbmForEachBlockDim threads.
template <typename Visit>
    requires std::invocable<Visit &, uint32_t, nanovdb::Coord const &, int64_t>
__device__ __forceinline__ void
forEachBatchVbmVoxel(const detail::BatchVbm &vbm,
                     const detail::BatchVbmLayout &layout,
                     Visit &&visit) {
    using VbmCache = detail::VbmCache;

    const detail::BatchVbmView view(
        layout, uint32_t(vbm.numGrids), vbm.blockCount, vbm.firstLeafID, vbm.jumpMap);
    const int slot        = int(threadIdx.x) & (VbmCache::kBlockWidth - 1);
    const uint64_t stride = uint64_t(gridDim.x) * kVbmBlocksPerCudaBlock;
    for (uint64_t vb =
             uint64_t(blockIdx.x) * kVbmBlocksPerCudaBlock + threadIdx.x / VbmCache::kBlockWidth;
         vb < vbm.blockCount;
         vb += stride) {
        uint32_t bi;
        nanovdb::Coord ijk;
        int64_t featureIdx;
        if (decodeBatchVbmVoxel(view, layout, vb, slot, bi, ijk, featureIdx)) {
            visit(bi, ijk, featureIdx);
        }
    }
}

template <typename Func, typename... Args>
__global__ void __launch_bounds__(kVbmForEachBlockDim)
forEachActiveVoxelVbmKernel(const detail::BatchVbm vbm,
                            const detail::BatchVbmLayout layout,
                            Func func,
                            Args... args) {
    forEachBatchVbmVoxel(vbm, layout, [&](uint32_t, const nanovdb::Coord &ijk, int64_t featureIdx) {
        func.perActiveVoxel(ijk, featureIdx, args...);
    });
}

} // namespace _private

/// Launch shape of launchBatchVbmKernel.
struct VbmLaunchOptions {
    /// Upper bound on the CUDA blocks launched; 0 means no cap. By default the launch covers every
    /// VBM block of the batch in one grid-stride step (up to INT32_MAX CUDA blocks), which keeps
    /// the most voxels in flight. A
    /// callback with a large per-voxel memory footprint (e.g. hundreds of tree probes) can thrash
    /// L1 at that concurrency; capping the blocks keeps fewer voxels in flight, and the kernel's
    /// grid-stride loop still visits every voxel. A kernel without a grid-stride loop (one slot
    /// per thread) must use the default and check on the host that one step covers the batch.
    uint32_t maxCudaBlocks = 0;
};

/// @brief Launch kernel<<<n, kVbmForEachBlockDim>>>(vbm, layout, kernelArgs...) over the batch's
/// VoxelBlockManagers on the current stream, building them on first use. A no-op for a batch
/// without active voxels. The kernel is expected to iterate with _private::forEachBatchVbmVoxel,
/// or to decode one slot per thread with _private::decodeBatchVbmVoxel under the default
/// (uncapped) launch shape.
/// @param options  Launch shape: n = min(ceil(blockCount / kVbmBlocksPerCudaBlock), INT32_MAX,
///                 options.maxCudaBlocks if nonzero).
template <typename... KernelParams, typename... KernelArgs>
    requires(sizeof...(KernelArgs) == sizeof...(KernelParams)) &&
            (std::convertible_to<KernelArgs, KernelParams> && ...)
void launchBatchVbmKernel(const fvdb::GridBatchData &batchHdl,
                          VbmLaunchOptions options,
                          void (*kernel)(detail::BatchVbm, detail::BatchVbmLayout, KernelParams...),
                          KernelArgs &&...kernelArgs) {
    TORCH_CHECK(batchHdl.device().is_cuda(), "Grid batch must be on a CUDA device");
    TORCH_CHECK(batchHdl.device().has_index(), "Grid batch device must have an index");
    c10::cuda::CUDAGuard deviceGuard(batchHdl.device());
    const auto stream = at::cuda::getCurrentCUDAStream(batchHdl.device().index());

    const detail::BatchVbm &vbm = batchHdl.vbm();
    if (vbm.blockCount == 0) {
        return;
    }
    const uint64_t cudaBlocks =
        (vbm.blockCount + _private::kVbmBlocksPerCudaBlock - 1) / _private::kVbmBlocksPerCudaBlock;
    uint64_t numBlocks = std::min<uint64_t>(cudaBlocks, std::numeric_limits<int32_t>::max());
    if (options.maxCudaBlocks > 0) {
        numBlocks = std::min<uint64_t>(numBlocks, options.maxCudaBlocks);
    }
    kernel<<<uint32_t(numBlocks), _private::kVbmForEachBlockDim, 0, stream>>>(
        vbm, detail::BatchVbmLayout::of(batchHdl), std::forward<KernelArgs>(kernelArgs)...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/// @brief launchBatchVbmKernel with the default launch shape (no block cap).
template <typename... KernelParams, typename... KernelArgs>
    requires(sizeof...(KernelArgs) == sizeof...(KernelParams)) &&
            (std::convertible_to<KernelArgs, KernelParams> && ...)
void launchBatchVbmKernel(const fvdb::GridBatchData &batchHdl,
                          void (*kernel)(detail::BatchVbm, detail::BatchVbmLayout, KernelParams...),
                          KernelArgs &&...kernelArgs) {
    launchBatchVbmKernel(
        batchHdl, VbmLaunchOptions{}, kernel, std::forward<KernelArgs>(kernelArgs)...);
}

/// @brief Run func.perActiveVoxel(ijk, featureIdx, args...) for every active voxel of every
/// grid in the batch, using the batch's VoxelBlockManagers: exactly one thread per active voxel
/// (plus each grid's partial last VBM block), independent of leaf occupancy.
///
/// The callback contract matches BasePerActiveVoxelProcessor::perActiveVoxel:
///     void perActiveVoxel(nanovdb::Coord const &ijk, int64_t featureIdx, Args...) const
/// where featureIdx is the batch-wide linear voxel index (cumVoxelsAt(bi) + in-grid index).
///
/// One kernel launch per batch; the first call on a batch also builds its VBMs. CUDA-only;
/// callers must fall back to the leaf-scan paths for CPU and PrivateUse1 grids.
template <typename Func, typename... Args>
void
forEachActiveVoxelVbmCUDA(const fvdb::GridBatchData &batchHdl, Func func, Args... args) {
    launchBatchVbmKernel(
        batchHdl, &_private::forEachActiveVoxelVbmKernel<Func, Args...>, func, args...);
}

} // namespace fvdb

#endif // FVDB_DETAIL_UTILS_CUDA_FOREACHVBMCUDA_CUH
