// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include "dispatch/detail/core_types.h"
#include "dispatch/torch/types.h"

#include <fvdb/GridBatchData.h>
#include <fvdb/detail/dispatch/ForEachActiveVoxel.cuh>
#include <fvdb/detail/ops/ActiveVoxelsInBoundsMask.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/ForEachCPU.h>
#include <fvdb/detail/utils/Utils.h>

#include <c10/cuda/CUDAException.h>
#include <torch/types.h>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Per-voxel CPU leaf-scan callback to compute a mask of the active grid voxels in a
/// bounding box for a batch of grids
inline void
activeGridVoxelInBoundsMaskCallback(int32_t batchIdx,
                                    int32_t leafIdx,
                                    int32_t voxelIdx,
                                    GridBatchData::Accessor gridAccessor,
                                    TorchAcc<int32_t, 3> bboxes,
                                    TorchAcc<bool, 1> outGridBoundsMask) {
    const nanovdb::CoordBBox maskBbox(
        nanovdb::Coord(bboxes[batchIdx][0][0], bboxes[batchIdx][0][1], bboxes[batchIdx][0][2]),
        nanovdb::Coord(bboxes[batchIdx][1][0], bboxes[batchIdx][1][1], bboxes[batchIdx][1][2]));

    const nanovdb::OnIndexGrid *grid = gridAccessor.grid(batchIdx);
    const typename nanovdb::OnIndexGrid::LeafNodeType &leaf =
        grid->tree().template getFirstNode<0>()[leafIdx];
    if (maskBbox.hasOverlap(leaf.bbox())) {
        const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(voxelIdx);
        if (leaf.isActive(voxelIdx) && maskBbox.isInside(ijk)) {
            const int64_t baseOffset = gridAccessor.voxelOffset(batchIdx);
            const int64_t idx        = baseOffset + (int64_t)leaf.getValue(voxelIdx) - 1;
            outGridBoundsMask[idx]   = true;
        }
    }
}

/// @brief Get a boolean mask of the active grid voxels of a batch of grids that lie inside each
/// grid's bounding box
/// @param gridBatch The batch of grids
/// @param batchBboxes (batchSize, 2, 3) int32 inclusive [min, max] bounding box per grid; a box
/// with min > max on any axis selects no voxels
/// @param outGridBoundsMask (totalVoxels,) bool mask, zero-initialized; set true for voxels inside
/// their grid's bounding box
template <torch::DeviceType DeviceTag>
void
GetActiveVoxelsInBoundsMask(const GridBatchData &gridBatch,
                            torch::Tensor &batchBboxes,
                            torch::Tensor &outGridBoundsMask) {
    if constexpr (DeviceTag == torch::kCUDA) {
        // One thread per active voxel through the batch's cached VoxelBlockManagers, reading the
        // bboxes as contiguous (batchSize, 2, 3) int32 [min, max] rows.
        TORCH_INTERNAL_ASSERT(batchBboxes.sizes() ==
                                  at::IntArrayRef({gridBatch.batchSize(), 2, 3}) &&
                              batchBboxes.is_contiguous() && outGridBoundsMask.is_contiguous());
        const int64_t bboxStride = batchBboxes.stride(0);
        const int32_t *bboxes    = batchBboxes.data_ptr<int32_t>();
        bool *outMask            = outGridBoundsMask.data_ptr<bool>();
        using CudaTag            = ::dispatch::tag<torch::kCUDA>;
        dispatch::forEachActiveVoxel(
            CudaTag{},
            gridBatch,
            [=] __hostdev__(CudaTag,
                            JIdxType batchIdx,
                            nanovdb::Coord ijk,
                            int64_t voxelIdx,
                            GridBatchData::Accessor) {
                const int32_t *b = bboxes + int64_t(batchIdx) * bboxStride;
                const nanovdb::CoordBBox maskBbox(nanovdb::Coord(b[0], b[1], b[2]),
                                                  nanovdb::Coord(b[3], b[4], b[5]));
                if (maskBbox.isInside(ijk)) {
                    outMask[voxelIdx] = true;
                }
            },
            dispatch::ActiveVoxelIteration::Vbm);
    } else {
        auto outMaskAcc = tensorAccessor<DeviceTag, bool, 1>(outGridBoundsMask);
        auto bboxAcc    = tensorAccessor<DeviceTag, int32_t, 3>(batchBboxes);
        auto cb         = [=](int32_t batchIdx,
                      int32_t leafIdx,
                      int32_t voxelIdx,
                      int32_t,
                      GridBatchData::Accessor gridAccessor) {
            activeGridVoxelInBoundsMaskCallback(
                batchIdx, leafIdx, voxelIdx, gridAccessor, bboxAcc, outMaskAcc);
        };
        forEachVoxelCPU(1, gridBatch, cb);
    }
}

template <torch::DeviceType DeviceTag>
JaggedTensor
ActiveVoxelsInBoundsMask(const GridBatchData &batchHdl,
                         const std::vector<nanovdb::Coord> &bboxMins,
                         const std::vector<nanovdb::Coord> &bboxMaxs) {
    batchHdl.checkNonEmptyGrid();
    TORCH_CHECK_VALUE(bboxMins.size() == static_cast<size_t>(batchHdl.batchSize()) &&
                          bboxMaxs.size() == bboxMins.size(),
                      "Expected one bounding box min and max per grid (",
                      batchHdl.batchSize(),
                      "), but got ",
                      bboxMins.size(),
                      " mins and ",
                      bboxMaxs.size(),
                      " maxs");

    // output storage
    auto opts = torch::TensorOptions().dtype(torch::kBool).device(batchHdl.device());
    torch::Tensor outGridBoundsMask = torch::zeros({batchHdl.totalVoxels()}, opts);

    // Fill the (batchSize, 2, 3) [min, max] table on the host and copy it once. Writing it element
    // by element into a device tensor launched six fill kernels per grid. On CUDA the host table is
    // pinned so the copy is asynchronous (the caching host allocator keeps it alive until the
    // copy completes) instead of synchronizing the stream.
    const bool pinned = batchHdl.device().is_cuda();
    torch::Tensor hostBboxes =
        torch::empty({batchHdl.batchSize(), 2, 3},
                     torch::TensorOptions().dtype(torch::kInt32).pinned_memory(pinned));
    auto hostBboxesAcc = hostBboxes.accessor<int32_t, 3>();
    for (int64_t batchIdx = 0; batchIdx < batchHdl.batchSize(); batchIdx++) {
        for (int32_t dimIdx = 0; dimIdx < 3; dimIdx++) {
            hostBboxesAcc[batchIdx][0][dimIdx] = bboxMins[batchIdx][dimIdx];
            hostBboxesAcc[batchIdx][1][dimIdx] = bboxMaxs[batchIdx][dimIdx];
        }
    }
    torch::Tensor batchBboxes = hostBboxes.to(batchHdl.device(), /*non_blocking=*/pinned);

    // create boolean mask of active voxels
    GetActiveVoxelsInBoundsMask<DeviceTag>(batchHdl, batchBboxes, outGridBoundsMask);

    return batchHdl.jaggedTensor(outGridBoundsMask);
}

JaggedTensor
activeVoxelsInBoundsMask(const GridBatchData &batchHdl,
                         const std::vector<nanovdb::Coord> &bboxMins,
                         const std::vector<nanovdb::Coord> &bboxMaxs) {
    return FVDB_DISPATCH_KERNEL_DEVICE(batchHdl.device(), [&]() {
        return ActiveVoxelsInBoundsMask<DeviceTag>(batchHdl, bboxMins, bboxMaxs);
    });
}

} // namespace ops
} // namespace detail
} // namespace fvdb
