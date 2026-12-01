// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include "dispatch/detail/core_types.h"
#include "dispatch/torch/types.h"

#include <fvdb/detail/dispatch/ForEachActiveVoxel.cuh>
#include <fvdb/detail/ops/GridEdgeNetwork.h>
#include <fvdb/detail/utils/ForEachCPU.h>
#include <fvdb/detail/utils/Utils.h>

#include <nanovdb/NanoVDB.h>

#include <c10/cuda/CUDAException.h>

namespace fvdb {
namespace detail {
namespace ops {

/// @brief Writes the 8 corner vertices and 12 edges of active voxel voxIjk of grid batchIdx, whose
/// batch-wide row is globalIdx. The outputs are contiguous: outV (8N, 3), outVBidx (8N),
/// outE (12N, 2) and outEBidx (12N).
__hostdev__ inline void
writeVoxelEdgeNetwork(int64_t batchIdx,
                      nanovdb::Coord voxIjk,
                      int64_t globalIdx,
                      GridBatchData::Accessor gridAccessor,
                      float *outV,
                      fvdb::JIdxType *outVBidx,
                      int64_t *outE,
                      fvdb::JIdxType *outEBidx,
                      bool returnVoxelCoordinates) {
    const int64_t baseOffset     = gridAccessor.voxelOffset(batchIdx);
    const VoxelCoordTransform tx = gridAccessor.primalTransform(batchIdx);
    const int64_t countV         = globalIdx * 8;
    const int64_t countE         = globalIdx * 12;

    for (int idx = 0; idx < 8; idx += 1) {
        const int32_t iz((idx & 1));
        const int32_t iy((idx & 2) >> 1);
        const int32_t ix((idx & 4) >> 2);
        nanovdb::Vec3f xyz = (voxIjk + nanovdb::Coord(ix, iy, iz)).asVec3s() - nanovdb::Vec3f(0.5);
        if (!returnVoxelCoordinates) {
            xyz = tx.applyInv(xyz);
        }

        for (int i = 0; i < 3; i += 1) {
            outV[(countV + idx) * 3 + i] = xyz[i];
        }
        outVBidx[countV + idx] = batchIdx;
    }

    const int64_t eBase = countV - baseOffset * 8;
    // The 12 cube edges as pairs of corner indices (see the corner numbering above).
    constexpr int32_t kEdgeCorners[12][2] = {{0, 1},
                                             {0, 2},
                                             {0, 4},
                                             {2, 3},
                                             {2, 6},
                                             {3, 7},
                                             {3, 1},
                                             {7, 6},
                                             {6, 4},
                                             {7, 5},
                                             {5, 4},
                                             {1, 5}};
#pragma unroll
    for (int i = 0; i < 12; i += 1) {
        outE[(countE + i) * 2 + 0] = kEdgeCorners[i][0] + eBase;
        outE[(countE + i) * 2 + 1] = kEdgeCorners[i][1] + eBase;
        outEBidx[countE + i]       = batchIdx;
    }
}

/// @brief Per-voxel (leaf scan) callback which computes the edge network for a batch of grids
inline void
gridEdgeNetworkCallback(int64_t batchIdx,
                        int32_t leafIdx,
                        int32_t voxelIdx,
                        GridBatchData::Accessor gridAccessor,
                        float *outV,
                        fvdb::JIdxType *outVBidx,
                        int64_t *outE,
                        fvdb::JIdxType *outEBidx,
                        bool returnVoxelCoordinates) {
    const nanovdb::OnIndexGrid *grid = gridAccessor.grid(batchIdx);
    const typename nanovdb::OnIndexGrid::LeafNodeType &leaf =
        grid->tree().template getFirstNode<0>()[leafIdx];
    if (leaf.isActive(voxelIdx)) {
        const int64_t globalIdx =
            gridAccessor.voxelOffset(batchIdx) + (int64_t)leaf.getValue(voxelIdx) - 1;
        writeVoxelEdgeNetwork(batchIdx,
                              leaf.offsetToGlobalCoord(voxelIdx),
                              globalIdx,
                              gridAccessor,
                              outV,
                              outVBidx,
                              outE,
                              outEBidx,
                              returnVoxelCoordinates);
    }
}

template <torch::DeviceType DeviceTag>
std::vector<JaggedTensor>
GridEdgeNetwork(const GridBatchData &batchHdl, bool returnVoxelCoordinates) {
    batchHdl.checkNonEmptyGrid();

    const auto totVoxels = batchHdl.totalVoxels();

    auto optsV         = torch::TensorOptions().dtype(torch::kFloat32).device(batchHdl.device());
    torch::Tensor outV = torch::empty({8 * totVoxels, 3}, optsV);

    auto optsE         = torch::TensorOptions().dtype(torch::kInt64).device(batchHdl.device());
    torch::Tensor outE = torch::empty({12 * totVoxels, 2}, optsE);

    auto optsBIdx = torch::TensorOptions().dtype(fvdb::JIdxScalarType).device(batchHdl.device());
    torch::Tensor outVBidx = torch::empty({8 * totVoxels}, optsBIdx);
    torch::Tensor outEBidx = torch::empty({12 * totVoxels}, optsBIdx);

    // All four outputs are freshly allocated, so contiguous.
    float *outVPtr              = outV.data_ptr<float>();
    fvdb::JIdxType *outVBidxPtr = outVBidx.data_ptr<fvdb::JIdxType>();
    int64_t *outEPtr            = outE.data_ptr<int64_t>();
    fvdb::JIdxType *outEBidxPtr = outEBidx.data_ptr<fvdb::JIdxType>();

    if constexpr (DeviceTag == torch::kCUDA) {
        // One thread per active voxel through the batch's cached VoxelBlockManagers.
        using CudaTag = ::dispatch::tag<torch::kCUDA>;
        dispatch::forEachActiveVoxel(
            CudaTag{},
            batchHdl,
            [=] __hostdev__(CudaTag,
                            JIdxType batchIdx,
                            nanovdb::Coord ijk,
                            int64_t voxelIdx,
                            GridBatchData::Accessor gridAccessor) {
                writeVoxelEdgeNetwork(batchIdx,
                                      ijk,
                                      voxelIdx,
                                      gridAccessor,
                                      outVPtr,
                                      outVBidxPtr,
                                      outEPtr,
                                      outEBidxPtr,
                                      returnVoxelCoordinates);
            },
            dispatch::ActiveVoxelIteration::Vbm);
    } else {
        auto cb = [=](int32_t batchIdx,
                      int32_t leafIdx,
                      int32_t voxelIdx,
                      int32_t,
                      GridBatchData::Accessor gridAccessor) {
            gridEdgeNetworkCallback(batchIdx,
                                    leafIdx,
                                    voxelIdx,
                                    gridAccessor,
                                    outVPtr,
                                    outVBidxPtr,
                                    outEPtr,
                                    outEBidxPtr,
                                    returnVoxelCoordinates);
        };
        forEachVoxelCPU(1, batchHdl, cb);
    }

    // FIXME: (@fwilliams) Be smarter about this
    const torch::Tensor outVBidx2 =
        batchHdl.batchSize() == 1 ? torch::empty({0}, optsBIdx) : outVBidx;
    const torch::Tensor outEBidx2 =
        batchHdl.batchSize() == 1 ? torch::empty({0}, optsBIdx) : outEBidx;
    return {JaggedTensor::from_data_indices_and_list_ids_unsafe(
                outV, outVBidx2, batchHdl.jlidx(), batchHdl.batchSize(), batchHdl.batchSize()),
            JaggedTensor::from_data_indices_and_list_ids_unsafe(
                outE, outEBidx2, batchHdl.jlidx(), batchHdl.batchSize(), batchHdl.batchSize())};
}

std::vector<JaggedTensor>
gridEdgeNetwork(const GridBatchData &gridHdl, bool returnVoxelCoordinates) {
    return FVDB_DISPATCH_KERNEL_DEVICE(gridHdl.device(), [&]() {
        return GridEdgeNetwork<DeviceTag>(gridHdl, returnVoxelCoordinates);
    });
}

} // namespace ops
} // namespace detail
} // namespace fvdb
