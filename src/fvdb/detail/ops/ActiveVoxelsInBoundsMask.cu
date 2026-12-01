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

/// @brief Per-voxel (leaf scan) callback to compute a mask of the active grid voxels in a bounding
/// box for a batch of grids
template <template <typename T, int32_t D> typename TorchAccessor>
__hostdev__ inline void
activeGridVoxelInBoundsMaskCallback(int32_t batchIdx,
                                    int32_t leafIdx,
                                    int32_t voxelIdx,
                                    GridBatchData::Accessor gridAccessor,
                                    TorchAccessor<int32_t, 3> bboxes,
                                    TorchAccessor<bool, 1> outGridBoundsMask) {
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

/// @brief Get a boolean mask of the active grid voxels for a batch of grids  (including disabled
/// coordinates in mutable grids)
/// @param gridBatch The batch of grids
/// @param batchBboxes The batch of bounding boxes
/// @param outGridCoords Tensor which will contain the output grid coordinates
template <torch::DeviceType DeviceTag>
void
GetActiveVoxelsInBoundsMask(const GridBatchData &gridBatch,
                            torch::Tensor &batchBboxes,
                            torch::Tensor &outGridBoundsMask) {
    if constexpr (DeviceTag == torch::kCUDA) {
        // One thread per active voxel through the batch's cached VoxelBlockManagers. The bboxes
        // are (batchSize, 2, 3) int32 [min, max] rows; both tensors are contiguous.
        const int32_t *bboxes = batchBboxes.data_ptr<int32_t>();
        bool *outMask         = outGridBoundsMask.data_ptr<bool>();
        using CudaTag         = ::dispatch::tag<torch::kCUDA>;
        dispatch::forEachActiveVoxel(
            CudaTag{},
            gridBatch,
            [=] __hostdev__(CudaTag,
                            JIdxType batchIdx,
                            nanovdb::Coord ijk,
                            int64_t voxelIdx,
                            GridBatchData::Accessor) {
                const int32_t *b = bboxes + int64_t(batchIdx) * 6;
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
            activeGridVoxelInBoundsMaskCallback<TorchAcc>(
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
