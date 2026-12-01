// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include "dispatch/detail/core_types.h"
#include "dispatch/torch/types.h"

#include <fvdb/detail/dispatch/ForEachActiveVoxel.cuh>
#include <fvdb/detail/ops/CoarseIjkForFineGrid.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/cuda/ForEachPrivateUse1.cuh>

#include <nanovdb/NanoVDB.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAMathCompat.h>

namespace fvdb::detail::ops {

// Per-voxel leaf-scan callback (PrivateUse1).
__device__ void
coarseIjkForFineGridVoxelCallback(int32_t bidx,
                                  int32_t lidx,
                                  int32_t vidx,
                                  int32_t cidx,
                                  const GridBatchData::Accessor batchAcc,
                                  nanovdb::Coord coarseningFactor,
                                  TorchRAcc64<int32_t, 2> outIJKData,
                                  TorchRAcc64<fvdb::JIdxType, 1> outIJKBIdx) {
    const nanovdb::OnIndexGrid *gridPtr = batchAcc.grid(bidx);
    const typename nanovdb::OnIndexGrid::LeafNodeType &leaf =
        gridPtr->tree().template getFirstNode<0>()[lidx];
    const int64_t baseOffset = batchAcc.voxelOffset(bidx);

    if (leaf.isActive(vidx)) {
        const int64_t value            = ((int64_t)leaf.getValue(vidx)) - 1;
        const int64_t index            = (baseOffset + value);
        const nanovdb::Coord fineIjk   = leaf.offsetToGlobalCoord(vidx);
        const nanovdb::Coord coarseIjk = (fineIjk.asVec3d() / coarseningFactor.asVec3d()).floor();
        outIJKData[index][0]           = coarseIjk[0];
        outIJKData[index][1]           = coarseIjk[1];
        outIJKData[index][2]           = coarseIjk[2];
        outIJKBIdx[index]              = bidx;
    }
}

namespace {

template <torch::DeviceType>
JaggedTensor dispatchCoarseIJKForFineGrid(const GridBatchData &batchHdl,
                                          nanovdb::Coord coarseningFactor);

template <>
JaggedTensor
dispatchCoarseIJKForFineGrid<torch::kCUDA>(const GridBatchData &batchHdl,
                                           nanovdb::Coord coarseningFactor) {
    TORCH_CHECK(batchHdl.device().is_cuda(), "GridBatchData must be on CUDA device");
    TORCH_CHECK(batchHdl.device().has_index(), "GridBatchData must have a valid index");

    const torch::TensorOptions optsData =
        torch::TensorOptions().dtype(torch::kInt32).device(batchHdl.device());
    const torch::TensorOptions optsBIdx =
        torch::TensorOptions().dtype(fvdb::JIdxScalarType).device(batchHdl.device());
    torch::Tensor outIJK = torch::empty({batchHdl.totalVoxels(), 3}, optsData);
    torch::Tensor outIJKBIdx =
        torch::empty({batchHdl.totalVoxels()}, optsBIdx); // TODO: Don't populate for single batch

    // One thread per active voxel through the batch's cached VoxelBlockManagers; voxelIdx is the
    // batch-wide row. Both outputs are freshly allocated, so contiguous.
    int32_t *outIJKPtr         = outIJK.data_ptr<int32_t>();
    fvdb::JIdxType *outBIdxPtr = outIJKBIdx.data_ptr<fvdb::JIdxType>();
    using CudaTag              = ::dispatch::tag<torch::kCUDA>;
    dispatch::forEachActiveVoxel(
        CudaTag{},
        batchHdl,
        [=] __hostdev__(CudaTag,
                        JIdxType bidx,
                        nanovdb::Coord fineIjk,
                        int64_t voxelIdx,
                        GridBatchData::Accessor) {
            const nanovdb::Coord coarseIjk =
                (fineIjk.asVec3d() / coarseningFactor.asVec3d()).floor();
            outIJKPtr[voxelIdx * 3 + 0] = coarseIjk[0];
            outIJKPtr[voxelIdx * 3 + 1] = coarseIjk[1];
            outIJKPtr[voxelIdx * 3 + 2] = coarseIjk[2];
            outBIdxPtr[voxelIdx]        = bidx;
        },
        dispatch::ActiveVoxelIteration::Vbm);

    return JaggedTensor::from_data_offsets_and_list_ids_unsafe(
        outIJK, batchHdl.voxelOffsets(), batchHdl.jlidx(), batchHdl.batchSize());
}

template <>
JaggedTensor
dispatchCoarseIJKForFineGrid<torch::kPrivateUse1>(const GridBatchData &batchHdl,
                                                  nanovdb::Coord coarseningFactor) {
    TORCH_CHECK(batchHdl.device().is_privateuseone(),
                "GridBatchData must be on PrivateUse1 device");

    const torch::TensorOptions optsData =
        torch::TensorOptions().dtype(torch::kInt32).device(batchHdl.device());
    const torch::TensorOptions optsBIdx =
        torch::TensorOptions().dtype(fvdb::JIdxScalarType).device(batchHdl.device());
    torch::Tensor outIJK = torch::empty({batchHdl.totalVoxels(), 3}, optsData);
    torch::Tensor outIJKBIdx =
        torch::empty({batchHdl.totalVoxels()}, optsBIdx); // TODO: Don't populate for single batch

    auto outIJKAcc = outIJK.packed_accessor64<int32_t, 2, torch::RestrictPtrTraits>();
    auto outIJKBIdxAcc =
        outIJKBIdx.packed_accessor64<fvdb::JIdxType, 1, torch::RestrictPtrTraits>();

    auto cb = [=] __device__(int32_t bidx,
                             int32_t lidx,
                             int32_t vidx,
                             int32_t cidx,
                             GridBatchData::Accessor bacc) {
        coarseIjkForFineGridVoxelCallback(
            bidx, lidx, vidx, cidx, bacc, coarseningFactor, outIJKAcc, outIJKBIdxAcc);
    };

    forEachVoxelPrivateUse1(1, batchHdl, cb);

    return JaggedTensor::from_data_offsets_and_list_ids_unsafe(
        outIJK, batchHdl.voxelOffsets(), batchHdl.jlidx(), batchHdl.batchSize());
}

} // namespace

JaggedTensor
coarseIJKForFineGrid(const GridBatchData &batchHdl, nanovdb::Coord coarseningFactor) {
    if (batchHdl.device().is_cuda()) {
        return dispatchCoarseIJKForFineGrid<torch::kCUDA>(batchHdl, coarseningFactor);
    } else if (batchHdl.device().is_privateuseone()) {
        return dispatchCoarseIJKForFineGrid<torch::kPrivateUse1>(batchHdl, coarseningFactor);
    }
    TORCH_CHECK(false, "coarseIJKForFineGrid only supports CUDA and PrivateUse1 devices");
}

} // namespace fvdb::detail::ops
