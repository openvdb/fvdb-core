// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>
#include <fvdb/detail/ops/BuildMergedGrids.h>
#include <fvdb/detail/ops/BuildPointTruncationShell.h>
#include <fvdb/detail/ops/IntegrateTSDF.h>
#include <fvdb/detail/ops/PersistentTSDFState.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/cuda/GridDim.h>

#include <nanovdb/math/Math.h>

#include <ATen/OpMathType.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <c10/util/Half.h>
#include <c10/util/intrusive_ptr.h>

#include <cuda_fp16.h>

#include <optional>

namespace fvdb::detail::ops {

template <typename ScalarType>
__global__ __launch_bounds__(DEFAULT_BLOCK_DIM) void
unprojectDepthmapKernel(int64_t imageWidth,
                        int64_t imageHeight,
                        fvdb::TorchRAcc64<ScalarType, 3> invProjMats,
                        fvdb::TorchRAcc64<ScalarType, 3> camToWorldMats,
                        fvdb::TorchRAcc64<ScalarType, 3> depthImages,
                        fvdb::TorchRAcc64<ScalarType, 3> outPoints) {
    using Vec3T = nanovdb::math::Vec3<ScalarType>;
    using Vec4T = nanovdb::math::Vec4<ScalarType>;
    using Mat3T = nanovdb::math::Mat3<ScalarType>;
    using Mat4T = nanovdb::math::Mat4<ScalarType>;

    const auto batchSize = invProjMats.size(0);

    const auto sharedMat3x3NumElements = batchSize * 3 * 3;
    const auto sharedMat4x4NumElements = batchSize * 4 * 4;

    extern __shared__ uint8_t sharedData[];

    Mat3T *sharedInvProjMats    = reinterpret_cast<Mat3T *>(sharedData);
    Mat4T *sharedCamToWorldMats = reinterpret_cast<Mat4T *>(sharedData + batchSize * sizeof(Mat3T));

    // Load view and projection matrices into shared memory
    if (threadIdx.x < sharedMat3x3NumElements) {
        const auto batchIdx                         = threadIdx.x / 9;
        const auto rowIdx                           = (threadIdx.x % 9) / 3;
        const auto colIdx                           = threadIdx.x % 3;
        sharedInvProjMats[batchIdx][rowIdx][colIdx] = invProjMats[batchIdx][rowIdx][colIdx];
    } else if (threadIdx.x < sharedMat3x3NumElements + sharedMat4x4NumElements) {
        const auto baseIdx                             = threadIdx.x - sharedMat3x3NumElements;
        const auto batchIdx                            = baseIdx / 16;
        const auto rowIdx                              = (baseIdx % 16) / 4;
        const auto colIdx                              = baseIdx % 4;
        sharedCamToWorldMats[batchIdx][rowIdx][colIdx] = camToWorldMats[batchIdx][rowIdx][colIdx];
    }

    __syncthreads();

    // Parallelize over all pixels in all images
    const auto problemSize = imageWidth * imageHeight * batchSize;
    for (auto idx = blockIdx.x * blockDim.x + threadIdx.x; idx < problemSize;
         idx += blockDim.x * gridDim.x) {
        const auto batchIdx = idx / (imageWidth * imageHeight); // [0, batchSize-1]
        const auto pixelIdx = idx % (imageWidth * imageHeight); // [0, imageWidth*imageHeight-1]
        const auto rowIdx   = pixelIdx / imageWidth;            // [0, imageHeight-1]
        const auto colIdx   = pixelIdx % imageWidth;            // [0, imageWidth-1]

        if (rowIdx >= imageHeight || colIdx >= imageWidth) {
            continue;
        }

        const auto depth           = depthImages[batchIdx][rowIdx][colIdx];
        const Vec3T screenSpacePos = {
            static_cast<ScalarType>(colIdx), static_cast<ScalarType>(rowIdx), ScalarType(1)};
        const Vec3T camSpacePos = (sharedInvProjMats[batchIdx] * screenSpacePos) * depth;

        const Vec4T camSpacePosHomogeneous = {
            camSpacePos[0], camSpacePos[1], camSpacePos[2], ScalarType(1)};
        const Vec4T worldSpacePos = sharedCamToWorldMats[batchIdx] * camSpacePosHomogeneous;

        outPoints[batchIdx][pixelIdx][0] = worldSpacePos[0] / worldSpacePos[3];
        outPoints[batchIdx][pixelIdx][1] = worldSpacePos[1] / worldSpacePos[3];
        outPoints[batchIdx][pixelIdx][2] = worldSpacePos[2] / worldSpacePos[3];
    }
}

torch::Tensor
unprojectDepthMapToPoints(const torch::Tensor &depthImages,
                          const torch::Tensor &projectionMatrices,
                          const torch::Tensor &invProjectionMatrices,
                          const torch::Tensor &camToWorldMatrices) {
    const c10::cuda::CUDAGuard device_guard(depthImages.device());

    const int64_t batchSize      = depthImages.size(0);
    const int64_t imageHeight    = depthImages.size(1);
    const int64_t imageWidth     = depthImages.size(2);
    const int64_t pointsPerImage = imageHeight * imageWidth;
    const int64_t numPoints      = batchSize * pointsPerImage;

    torch::Tensor outUnprojectedPoints =
        torch::empty({batchSize, pointsPerImage, 3}, depthImages.options());

    AT_DISPATCH_V2(
        depthImages.scalar_type(),
        "unprojectDepthmapKernel",
        AT_WRAP([&]() {
            using Mat3T = nanovdb::math::Mat3<scalar_t>;
            using Mat4T = nanovdb::math::Mat4<scalar_t>;

            const auto numSharedScalars = batchSize * 3 * 3 + batchSize * 4 * 4;
            const auto problemSize      = std::max(numPoints, numSharedScalars);
            const auto numBlocks        = GET_BLOCKS(problemSize, DEFAULT_BLOCK_DIM);
            const auto sharedSize       = batchSize * (sizeof(Mat3T) + sizeof(Mat4T));

            at::cuda::CUDAStream stream =
                at::cuda::getCurrentCUDAStream(depthImages.device().index());

            if (cudaFuncSetAttribute(unprojectDepthmapKernel<scalar_t>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     sharedSize) != cudaSuccess) {
                AT_ERROR("Failed to set maximum shared memory size (requested ",
                         sharedSize,
                         " bytes), try lowering tile_size.");
            }
            unprojectDepthmapKernel<<<numBlocks, DEFAULT_BLOCK_DIM, sharedSize, stream>>>(
                imageWidth,
                imageHeight,
                invProjectionMatrices.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                camToWorldMatrices.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                depthImages.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                outUnprojectedPoints.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);

    return outUnprojectedPoints;
}

c10::intrusive_ptr<GridBatchData>
buildPointGrid(const double truncationMargin,
               const torch::Tensor &unprojectedPoints,
               const torch::Tensor &weightImages,
               const GridBatchData &grid) {
    // Pack the [B, N, 3] contiguous-per-batch unprojected-points
    // tensor into a JaggedTensor so we can hit the shared
    // buildPointTruncationShell primitive that the LiDAR integrator
    // also uses. Empty weights mean every pixel counts, matching
    // integrateTSDFKernel's convention.
    const int64_t batchSize         = unprojectedPoints.size(0);
    const JaggedTensor jaggedPoints = [&]() {
        if (weightImages.size(0) == 0) {
            std::vector<torch::Tensor> jaggedPointsList;
            jaggedPointsList.reserve(batchSize);
            for (int64_t i = 0; i < batchSize; ++i) {
                jaggedPointsList.push_back(unprojectedPoints[i]);
            }
            return JaggedTensor(jaggedPointsList);
        }

        // Only the pixels integrateTSDFKernel can integrate (it skips weight <= 0) may size the
        // grid. The depth at a zero-weight pixel is untrusted by construction, so unprojecting it
        // could grow the allocation without bound around a sample that is never integrated.
        // The points are removed, not moved, so they add no voxels at all. Reading back the number
        // kept is this step's one device sync.
        const torch::Tensor keep    = weightImages.reshape({batchSize, -1}).le(0).logical_not();
        const torch::Tensor counts  = keep.sum(1);
        const int64_t numKept       = counts.sum().item<int64_t>();
        const torch::Tensor keptIdx = at::nonzero_static(keep.reshape({-1}), numKept).reshape({-1});
        const torch::Tensor keptPoints =
            unprojectedPoints.reshape({-1, 3}).index_select(0, keptIdx);
        const torch::Tensor offsets =
            torch::cat({torch::zeros({1}, counts.options()), counts.cumsum(0)})
                .to(JOffsetsScalarType);
        const torch::Tensor listIds = torch::empty({0, 1}, counts.options().dtype(JLIdxScalarType));
        return JaggedTensor::from_data_offsets_and_list_ids_unsafe(
            keptPoints, offsets, listIds, batchSize);
    }();

    return buildPointTruncationShell(jaggedPoints, grid, truncationMargin);
}

#define DISPATCH_FEATURE_TYPE(...)                                \
    if (hasFeatures && features.scalar_type() == torch::kUInt8) { \
        using feature_t = uint8_t;                                \
        __VA_ARGS__();                                            \
    } else {                                                      \
        using feature_t = scalar_t;                               \
        __VA_ARGS__();                                            \
    }

// Integrates one depth frame into every visible voxel of the union grid,
// carrying forward base-grid values for voxels the frame doesn't touch.
// Visible voxels in front of the surface (zDiff >= truncation) blend
// toward +1, which carves free space.
template <typename ScalarDataType, typename FeatureScalarDataType = ScalarDataType>
__global__ __launch_bounds__(DEFAULT_BLOCK_DIM) void
integrateTSDFKernel(const ScalarDataType truncationMargin,
                    const int64_t imageWidth,
                    const int64_t imageHeight,
                    const bool hasFeatures,
                    const bool hasWeights,
                    const fvdb::TorchRAcc64<ScalarDataType, 3> projMats,
                    const fvdb::TorchRAcc64<ScalarDataType, 3> invProjMats,
                    const fvdb::TorchRAcc64<ScalarDataType, 3> worldToCamMats,
                    const fvdb::TorchRAcc64<ScalarDataType, 3> camToWorldMats,
                    const fvdb::TorchRAcc64<ScalarDataType, 3> depthImages,
                    const fvdb::TorchRAcc64<FeatureScalarDataType, 4> featureImages,
                    const fvdb::TorchRAcc64<ScalarDataType, 3> weightImages,
                    const fvdb::BatchGridAccessor baseGridAcc,
                    const fvdb::BatchGridAccessor unionGridAcc,
                    const fvdb::JaggedRAcc64<ScalarDataType, 1> tsdfAcc,
                    const fvdb::JaggedRAcc64<ScalarDataType, 1> weightsAcc,
                    const fvdb::JaggedRAcc64<FeatureScalarDataType, 2> featuresAcc,
                    fvdb::TorchRAcc64<ScalarDataType, 1> outTsdfAcc,
                    fvdb::TorchRAcc64<ScalarDataType, 1> outWeightsAcc,
                    fvdb::TorchRAcc64<FeatureScalarDataType, 2> outFeaturesAcc) {
    using ScalarType        = at::opmath_type<ScalarDataType>;
    using FeatureScalarType = at::opmath_type<FeatureScalarDataType>;

    using GridT        = nanovdb::ValueOnIndex;
    using LeafNodeType = nanovdb::NanoGrid<GridT>::LeafNodeType;
    using Vec3T        = nanovdb::math::Vec3<ScalarType>;
    using Vec4T        = nanovdb::math::Vec4<ScalarType>;
    using Mat3T        = nanovdb::math::Mat3<ScalarType>;
    using Mat4T        = nanovdb::math::Mat4<ScalarType>;

    constexpr uint64_t VOXELS_PER_LEAF = nanovdb::NanoTree<GridT>::LeafNodeType::NUM_VALUES;

    const auto batchSize = projMats.size(0);

    // Grab pointers to the transformation matrices in shared memory
    extern __shared__ uint8_t sharedData[];
    Mat3T *sharedProjMats       = reinterpret_cast<Mat3T *>(sharedData);
    Mat4T *sharedWorldToCamMats = reinterpret_cast<Mat4T *>(sharedData + batchSize * sizeof(Mat3T));
    Mat3T *sharedInvProjMats =
        reinterpret_cast<Mat3T *>(sharedData + batchSize * (sizeof(Mat3T) + sizeof(Mat4T)));
    Mat4T *sharedCamToWorldMats = reinterpret_cast<Mat4T *>(
        sharedData + batchSize * (sizeof(Mat3T) + sizeof(Mat4T) + sizeof(Mat3T)));

    const auto sharedMat3x3NumElements = batchSize * 3 * 3;
    const auto sharedMat4x4NumElements = batchSize * 4 * 4;

    // Load view and projection matrices into shared memory
    if (threadIdx.x < sharedMat3x3NumElements) {
        const auto batchIdx                      = threadIdx.x / 9;
        const auto rowIdx                        = (threadIdx.x % 9) / 3;
        const auto colIdx                        = threadIdx.x % 3;
        sharedProjMats[batchIdx][rowIdx][colIdx] = ScalarType(projMats[batchIdx][rowIdx][colIdx]);
    } else if (threadIdx.x < sharedMat3x3NumElements + sharedMat4x4NumElements) {
        const auto baseIdx  = threadIdx.x - sharedMat3x3NumElements;
        const auto batchIdx = baseIdx / 16;
        const auto rowIdx   = (baseIdx % 16) / 4;
        const auto colIdx   = baseIdx % 4;
        sharedWorldToCamMats[batchIdx][rowIdx][colIdx] =
            ScalarType(worldToCamMats[batchIdx][rowIdx][colIdx]);
    } else if (threadIdx.x < 2 * sharedMat3x3NumElements + sharedMat4x4NumElements) {
        const auto baseIdx  = threadIdx.x - sharedMat3x3NumElements - sharedMat4x4NumElements;
        const auto batchIdx = baseIdx / 9;
        const auto rowIdx   = (baseIdx % 9) / 3;
        const auto colIdx   = baseIdx % 3;
        sharedInvProjMats[batchIdx][rowIdx][colIdx] =
            ScalarType(invProjMats[batchIdx][rowIdx][colIdx]);
    }

    __syncthreads();

    // Parallelize over all voxels in the leaf nodes (whether enabled or not)
    const auto problemSize = unionGridAcc.totalLeaves() * VOXELS_PER_LEAF;
    for (auto idx = blockIdx.x * blockDim.x + threadIdx.x; idx < problemSize;
         idx += blockDim.x * gridDim.x) {
        // Which leaf we're in relative to all grids in the batch
        const int64_t cumUnionLeafIdx = static_cast<int64_t>(idx / VOXELS_PER_LEAF);

        // Which grid we're in
        const fvdb::JIdxType batchIdx = unionGridAcc.leafBatchIndex(cumUnionLeafIdx);

        // Which leaf we're in relative to the grid
        const int64_t unionLeafIdx = cumUnionLeafIdx - unionGridAcc.leafOffset(batchIdx);

        // Which voxel we're in relative to the leaf
        const int64_t unionLeafVoxelIdx =
            static_cast<int64_t>((idx - cumUnionLeafIdx * VOXELS_PER_LEAF));

        // Get pointers to each grid
        const nanovdb::NanoGrid<GridT> *unionGrid = unionGridAcc.grid(batchIdx);
        const nanovdb::NanoGrid<GridT> *baseGrid  = baseGridAcc.grid(batchIdx);

        // Get the leaf node in the union grid
        const LeafNodeType &unionLeaf = unionGrid->tree().template getFirstNode<0>()[unionLeafIdx];

        // Get the ijk coordinate of the current voxel
        const nanovdb::Coord ijk = unionLeaf.offsetToGlobalCoord(unionLeafVoxelIdx);

        // Which sidecar index the current voxel in the union grid corresponds to
        const int64_t unionWriteOffset =
            unionGridAcc.voxelOffset(batchIdx) +
            static_cast<int64_t>(unionLeaf.getValue(unionLeafVoxelIdx)) - 1;

        // If this is not an active voxel in the union grid, skip it
        if (unionWriteOffset < 0) {
            continue;
        }

        // World space position of the voxel in the union grid
        const Vec3T voxelWorldPos = unionGridAcc.primalTransform(batchIdx).applyInv<ScalarType>(
            ScalarType(ijk[0]), ScalarType(ijk[1]), ScalarType(ijk[2]));

        const Vec4T voxelWorldPosHomogeneous = {
            voxelWorldPos[0], voxelWorldPos[1], voxelWorldPos[2], ScalarType(1.0)};
        const Vec4T voxelPosCamSpace    = sharedWorldToCamMats[batchIdx] * voxelWorldPosHomogeneous;
        const Vec3T voxelPosCamSpace3d  = {voxelPosCamSpace[0] / voxelPosCamSpace[3],
                                           voxelPosCamSpace[1] / voxelPosCamSpace[3],
                                           voxelPosCamSpace[2] / voxelPosCamSpace[3]};
        const Vec3T voxelPosProjSpace   = sharedProjMats[batchIdx] * voxelPosCamSpace3d;
        const Vec3T voxelPosScreenSpace = {voxelPosProjSpace[0] / voxelPosProjSpace[2],
                                           voxelPosProjSpace[1] / voxelPosProjSpace[2],
                                           ScalarType(1.0)};

        const int64_t voxelPosScreenSpaceX = int64_t(voxelPosScreenSpace[0]);
        const int64_t voxelPosScreenSpaceY = int64_t(voxelPosScreenSpace[1]);

        const auto baseGridTreeAccessor = baseGrid->getAccessor();
        const int64_t baseGridOffset    = baseGridAcc.voxelOffset(batchIdx) +
                                       static_cast<int64_t>(baseGridTreeAccessor.getValue(ijk)) - 1;

        const bool voxelInBaseGrid = baseGridOffset >= 0;

        const auto copyOldToNew = [&]() {
            if (voxelInBaseGrid) {
                outWeightsAcc[unionWriteOffset] = weightsAcc.data()[baseGridOffset];
                outTsdfAcc[unionWriteOffset]    = tsdfAcc.data()[baseGridOffset];
                if (hasFeatures) {
                    for (auto i = 0; i < outFeaturesAcc.size(1); ++i) {
                        outFeaturesAcc[unionWriteOffset][i] = featuresAcc.data()[baseGridOffset][i];
                    }
                }
            } else {
                outWeightsAcc[unionWriteOffset] = ScalarDataType(0);
                outTsdfAcc[unionWriteOffset]    = ScalarDataType(0);
                if (hasFeatures) {
                    for (auto i = 0; i < outFeaturesAcc.size(1); ++i) {
                        outFeaturesAcc[unionWriteOffset][i] = ScalarDataType(0);
                    }
                }
            }
        };

        // This voxel is not visible in the image, so just copy whatever value was in the base grid
        const bool voxelIsVisible =
            (voxelPosScreenSpaceX >= 0 && voxelPosScreenSpaceX < imageWidth &&
             voxelPosScreenSpaceY >= 0 && voxelPosScreenSpaceY < imageHeight &&
             voxelPosCamSpace3d[2] > 0.0f);
        if (!voxelIsVisible) {
            copyOldToNew();
            continue;
        }

        const ScalarType pixelDepth =
            ScalarType(depthImages[batchIdx][voxelPosScreenSpaceY][voxelPosScreenSpaceX]);
        const ScalarType voxelDepth                = voxelPosCamSpace3d.length();
        const Vec3T voxelScreenSpacePosHomogeneous = {
            ScalarType(voxelPosScreenSpaceX), ScalarType(voxelPosScreenSpaceY), ScalarType(1.0)};
        const Vec3T unprojectedPixelPosCamSpace =
            (sharedInvProjMats[batchIdx] * voxelScreenSpacePosHomogeneous) * pixelDepth;

        // const ScalarType zDiff = unprojectedPixelPosCamSpace[2] - voxelPosCamSpace3d[2];
        const ScalarType zDiff = pixelDepth - voxelPosCamSpace3d[2];

        // If the voxel is too far behind the point, then it's not visible and we don't know
        // what the value is, so we copy teh value from the base grid
        if (zDiff > -ScalarType(truncationMargin)) {
            const ScalarType oldWeight =
                voxelInBaseGrid ? ScalarType(weightsAcc.data()[baseGridOffset]) : ScalarType(0);
            const ScalarType oldTsdf =
                voxelInBaseGrid ? ScalarType(tsdfAcc.data()[baseGridOffset]) : ScalarType(0);
            const ScalarType tsdf =
                nanovdb::math::Min(ScalarType(1), zDiff / ScalarType(truncationMargin));

            const ScalarType pixelWeight = [&]() {
                if (hasWeights) {
                    return ScalarType(
                        weightImages[batchIdx][voxelPosScreenSpaceY][voxelPosScreenSpaceX]);
                } else {
                    return ScalarType{1};
                }
            }();

            if (pixelWeight <= ScalarType(0)) {
                // If the new weight is zero, we don't update the TSDF or features
                copyOldToNew();
                continue;
            }
            const ScalarType newWeight =
                oldWeight + pixelWeight; // ScalarType(1) + oldWeight * pixelWeight;
            const ScalarType newTsdf     = (oldWeight * oldTsdf + pixelWeight * tsdf) / newWeight;
            outTsdfAcc[unionWriteOffset] = ScalarDataType(newTsdf);
            outWeightsAcc[unionWriteOffset] = ScalarDataType(newWeight);
            if (hasFeatures) {
                for (auto i = 0; i < outFeaturesAcc.size(1); ++i) {
                    const ScalarType pixelFeatureI = ScalarType(
                        featureImages[batchIdx][voxelPosScreenSpaceY][voxelPosScreenSpaceX][i]);
                    const ScalarType oldFeatureI =
                        voxelInBaseGrid ? ScalarType(featuresAcc.data()[baseGridOffset][i])
                                        : ScalarType(0);
                    outFeaturesAcc[unionWriteOffset][i] = FeatureScalarDataType(
                        (oldWeight * oldFeatureI + pixelWeight * pixelFeatureI) / newWeight);
                }
            }
        } else {
            copyOldToNew();
            continue;
        }
    }
}

// Integrates one depth frame into the voxels of its truncation shell only,
// reading and writing the accumulator in place. Used by the multi-frame
// integrator, whose accumulator already holds every carried-forward voxel.
// Voxels outside the shell are left untouched, so free space is not carved.
template <typename ScalarDataType, typename FeatureScalarDataType = ScalarDataType>
__global__ __launch_bounds__(DEFAULT_BLOCK_DIM) void
integrateShellKernel(const ScalarDataType truncationMargin,
                     const int64_t imageWidth,
                     const int64_t imageHeight,
                     const bool hasFeatures,
                     const bool hasWeights,
                     const fvdb::TorchRAcc64<ScalarDataType, 3> projMats,
                     const fvdb::TorchRAcc64<ScalarDataType, 3> invProjMats,
                     const fvdb::TorchRAcc64<ScalarDataType, 3> worldToCamMats,
                     const fvdb::TorchRAcc64<ScalarDataType, 3> camToWorldMats,
                     const fvdb::TorchRAcc64<ScalarDataType, 3> depthImages,
                     const fvdb::TorchRAcc64<FeatureScalarDataType, 4> featureImages,
                     const fvdb::TorchRAcc64<ScalarDataType, 3> weightImages,
                     const fvdb::BatchGridAccessor shellGridAcc,
                     const fvdb::BatchGridAccessor unionGridAcc,
                     fvdb::TorchRAcc64<ScalarDataType, 1> outTsdfAcc,
                     fvdb::TorchRAcc64<ScalarDataType, 1> outWeightsAcc,
                     fvdb::TorchRAcc64<FeatureScalarDataType, 2> outFeaturesAcc) {
    using ScalarType                   = at::opmath_type<ScalarDataType>;
    using FeatureScalarType            = at::opmath_type<FeatureScalarDataType>;
    using GridT                        = nanovdb::ValueOnIndex;
    using LeafNodeType                 = nanovdb::NanoGrid<GridT>::LeafNodeType;
    using Vec3T                        = nanovdb::math::Vec3<ScalarType>;
    using Vec4T                        = nanovdb::math::Vec4<ScalarType>;
    using Mat3T                        = nanovdb::math::Mat3<ScalarType>;
    using Mat4T                        = nanovdb::math::Mat4<ScalarType>;
    constexpr uint64_t VOXELS_PER_LEAF = nanovdb::NanoTree<GridT>::LeafNodeType::NUM_VALUES;

    const auto batchSize = projMats.size(0);

    // Per-batch projection and camera matrices, staged in shared memory.
    extern __shared__ uint8_t sharedData[];
    Mat3T *sharedProjMats       = reinterpret_cast<Mat3T *>(sharedData);
    Mat4T *sharedWorldToCamMats = reinterpret_cast<Mat4T *>(sharedData + batchSize * sizeof(Mat3T));
    Mat3T *sharedInvProjMats =
        reinterpret_cast<Mat3T *>(sharedData + batchSize * (sizeof(Mat3T) + sizeof(Mat4T)));
    Mat4T *sharedCamToWorldMats = reinterpret_cast<Mat4T *>(
        sharedData + batchSize * (sizeof(Mat3T) + sizeof(Mat4T) + sizeof(Mat3T)));

    const auto sharedMat3x3NumElements = batchSize * 3 * 3;
    const auto sharedMat4x4NumElements = batchSize * 4 * 4;
    if (threadIdx.x < sharedMat3x3NumElements) {
        const auto batchIdx                      = threadIdx.x / 9;
        const auto rowIdx                        = (threadIdx.x % 9) / 3;
        const auto colIdx                        = threadIdx.x % 3;
        sharedProjMats[batchIdx][rowIdx][colIdx] = ScalarType(projMats[batchIdx][rowIdx][colIdx]);
    } else if (threadIdx.x < sharedMat3x3NumElements + sharedMat4x4NumElements) {
        const auto baseIdx  = threadIdx.x - sharedMat3x3NumElements;
        const auto batchIdx = baseIdx / 16;
        const auto rowIdx   = (baseIdx % 16) / 4;
        const auto colIdx   = baseIdx % 4;
        sharedWorldToCamMats[batchIdx][rowIdx][colIdx] =
            ScalarType(worldToCamMats[batchIdx][rowIdx][colIdx]);
    } else if (threadIdx.x < 2 * sharedMat3x3NumElements + sharedMat4x4NumElements) {
        const auto baseIdx  = threadIdx.x - sharedMat3x3NumElements - sharedMat4x4NumElements;
        const auto batchIdx = baseIdx / 9;
        const auto rowIdx   = (baseIdx % 9) / 3;
        const auto colIdx   = baseIdx % 3;
        sharedInvProjMats[batchIdx][rowIdx][colIdx] =
            ScalarType(invProjMats[batchIdx][rowIdx][colIdx]);
    }
    __syncthreads();

    // Parallelise over the SHELL's voxels (not the full union). The
    // kernel loads matrices once per block and then only threads whose
    // idx falls inside the shell's 512 * numLeaves range do real
    // work; any thread whose idx is past the shell's total voxel
    // count just exits.
    const auto problemSize = shellGridAcc.totalLeaves() * VOXELS_PER_LEAF;
    for (auto idx = blockIdx.x * blockDim.x + threadIdx.x; idx < problemSize;
         idx += blockDim.x * gridDim.x) {
        const int64_t cumShellLeafIdx = static_cast<int64_t>(idx / VOXELS_PER_LEAF);
        const fvdb::JIdxType batchIdx = shellGridAcc.leafBatchIndex(cumShellLeafIdx);
        const int64_t shellLeafIdx    = cumShellLeafIdx - shellGridAcc.leafOffset(batchIdx);
        const int64_t shellLeafVoxelIdx =
            static_cast<int64_t>(idx - cumShellLeafIdx * VOXELS_PER_LEAF);

        const nanovdb::NanoGrid<GridT> *shellGrid = shellGridAcc.grid(batchIdx);
        const LeafNodeType &shellLeaf = shellGrid->tree().template getFirstNode<0>()[shellLeafIdx];
        // Shell leaves can have inactive slots (nanoVDB leaf nodes
        // are fixed 8^3, but only some slots are active).
        const int64_t shellVoxelValue =
            static_cast<int64_t>(shellLeaf.getValue(shellLeafVoxelIdx)) - 1;
        if (shellVoxelValue < 0)
            continue;

        const nanovdb::Coord ijk = shellLeaf.offsetToGlobalCoord(shellLeafVoxelIdx);
        const nanovdb::NanoGrid<GridT> *unionGrid = unionGridAcc.grid(batchIdx);
        const auto unionAcc                       = unionGrid->getAccessor();
        const int64_t unionOffset =
            unionGridAcc.voxelOffset(batchIdx) + static_cast<int64_t>(unionAcc.getValue(ijk)) - 1;
        if (unionOffset < 0)
            continue;

        // Project voxel to screen, frustum-check, apply TSDF blend.
        const Vec3T voxelWorldPos = unionGridAcc.primalTransform(batchIdx).applyInv<ScalarType>(
            ScalarType(ijk[0]), ScalarType(ijk[1]), ScalarType(ijk[2]));
        const Vec4T voxelWorldPosHomogeneous = {
            voxelWorldPos[0], voxelWorldPos[1], voxelWorldPos[2], ScalarType(1.0)};
        const Vec4T voxelPosCamSpace    = sharedWorldToCamMats[batchIdx] * voxelWorldPosHomogeneous;
        const Vec3T voxelPosCamSpace3d  = {voxelPosCamSpace[0] / voxelPosCamSpace[3],
                                           voxelPosCamSpace[1] / voxelPosCamSpace[3],
                                           voxelPosCamSpace[2] / voxelPosCamSpace[3]};
        const Vec3T voxelPosProjSpace   = sharedProjMats[batchIdx] * voxelPosCamSpace3d;
        const Vec3T voxelPosScreenSpace = {voxelPosProjSpace[0] / voxelPosProjSpace[2],
                                           voxelPosProjSpace[1] / voxelPosProjSpace[2],
                                           ScalarType(1.0)};
        const int64_t voxelPosScreenSpaceX = int64_t(voxelPosScreenSpace[0]);
        const int64_t voxelPosScreenSpaceY = int64_t(voxelPosScreenSpace[1]);

        const bool voxelIsVisible =
            (voxelPosScreenSpaceX >= 0 && voxelPosScreenSpaceX < imageWidth &&
             voxelPosScreenSpaceY >= 0 && voxelPosScreenSpaceY < imageHeight &&
             voxelPosCamSpace3d[2] > 0.0f);
        // Not visible -> the inject pass has already carried the old
        // value forward (or left the slot at zero for shell-only
        // voxels, which is the correct initial state).
        if (!voxelIsVisible)
            continue;

        const ScalarType pixelDepth =
            ScalarType(depthImages[batchIdx][voxelPosScreenSpaceY][voxelPosScreenSpaceX]);
        const ScalarType zDiff = pixelDepth - voxelPosCamSpace3d[2];
        // Written as !(zDiff > -T), not zDiff <= -T, so a NaN depth pixel (a common "no data"
        // marker) is skipped like a voxel behind the surface, as integrateTSDFKernel does.
        if (!(zDiff > -ScalarType(truncationMargin)))
            continue;

        const ScalarType pixelWeight = [&]() {
            if (hasWeights) {
                return ScalarType(
                    weightImages[batchIdx][voxelPosScreenSpaceY][voxelPosScreenSpaceX]);
            } else {
                return ScalarType{1};
            }
        }();
        if (pixelWeight <= ScalarType(0))
            continue;

        const ScalarType tsdf =
            nanovdb::math::Min(ScalarType(1), zDiff / ScalarType(truncationMargin));
        // Read-modify-write: the old value was either written by the
        // inject pass (for voxels in base) or is zero (for shell-only
        // voxels, torch::zeros initialisation). Stream ordering
        // guarantees inject completes before this kernel launches.
        const ScalarType oldWeight = ScalarType(outWeightsAcc[unionOffset]);
        const ScalarType oldTsdf   = ScalarType(outTsdfAcc[unionOffset]);
        const ScalarType newWeight = oldWeight + pixelWeight;
        const ScalarType newTsdf   = (oldWeight * oldTsdf + pixelWeight * tsdf) / newWeight;
        outTsdfAcc[unionOffset]    = ScalarDataType(newTsdf);
        outWeightsAcc[unionOffset] = ScalarDataType(newWeight);
        if (hasFeatures) {
            for (int64_t i = 0; i < outFeaturesAcc.size(1); ++i) {
                const ScalarType pixelFeatureI = ScalarType(
                    featureImages[batchIdx][voxelPosScreenSpaceY][voxelPosScreenSpaceX][i]);
                const ScalarType oldFeatureI   = ScalarType(outFeaturesAcc[unionOffset][i]);
                outFeaturesAcc[unionOffset][i] = FeatureScalarDataType(
                    (oldWeight * oldFeatureI + pixelWeight * pixelFeatureI) / newWeight);
            }
        }
    }
}

std::tuple<JaggedTensor, JaggedTensor, JaggedTensor>
doIntegrate(const float truncationMargin,
            const torch::Tensor &depthImages,
            const torch::Tensor &featureImages,
            const torch::Tensor &weightImages,
            const torch::Tensor &projectionMatrices,
            const torch::Tensor &invProjectionMatrices,
            const torch::Tensor &camToWorldMatrices,
            const torch::Tensor &worldToCamMatrices,
            const GridBatchData &unionGrid,
            const GridBatchData &baseGrid,
            const JaggedTensor &tsdf,
            const JaggedTensor &weights,
            const JaggedTensor &features) {
    const c10::cuda::CUDAGuard device_guard(tsdf.device());

    const int64_t batchSize      = depthImages.size(0);
    const int64_t imageHeight    = depthImages.size(1);
    const int64_t imageWidth     = depthImages.size(2);
    const int64_t totalOutVoxels = unionGrid.totalVoxels();
    const int64_t featureDim     = features.rsize(-1);
    const bool hasFeatures       = featureDim > 0;
    const bool hasWeights        = weightImages.size(0) > 0;

    torch::Tensor outWeights = torch::zeros({totalOutVoxels}, weights.jdata().options());
    torch::Tensor outTsdf    = torch::zeros({totalOutVoxels}, tsdf.jdata().options());
    torch::Tensor outFeatures =
        torch::empty({totalOutVoxels, featureDim}, features.jdata().options());

    AT_DISPATCH_V2(
        tsdf.scalar_type(),
        "integrateTSDFKernel",
        AT_WRAP([&]() {
            using shared_scalar_t              = at::opmath_type<scalar_t>;
            using SharedMat3T                  = nanovdb::math::Mat3<shared_scalar_t>;
            using SharedMat4T                  = nanovdb::math::Mat4<shared_scalar_t>;
            constexpr uint64_t VOXELS_PER_LEAF = nanovdb::OnIndexTree::LeafNodeType::NUM_VALUES;
            const auto numUnionLeaves          = unionGrid.totalLeaves();
            const auto numSharedScalars        = 2 * batchSize * 3 * 3 + 2 * batchSize * 4 * 4;
            const auto problemSize =
                std::max(numUnionLeaves * VOXELS_PER_LEAF, uint64_t(numSharedScalars));
            const auto sharedMemSize =
                2 * batchSize * sizeof(SharedMat3T) + 2 * batchSize * sizeof(SharedMat4T);
            const auto numBlocks = GET_BLOCKS(problemSize, DEFAULT_BLOCK_DIM);

            const auto dtype                = tsdf.scalar_type();
            const auto projMatsCasted       = projectionMatrices.to(dtype);
            const auto invProjMatsCasted    = invProjectionMatrices.to(dtype);
            const auto camToWorldMatsCasted = camToWorldMatrices.to(dtype);
            const auto worldToCamMatsCasted = worldToCamMatrices.to(dtype);

            at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream(tsdf.device().index());

            DISPATCH_FEATURE_TYPE([&]() {
                if (cudaFuncSetAttribute(integrateTSDFKernel<scalar_t, feature_t>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         sharedMemSize) != cudaSuccess) {
                    AT_ERROR("Failed to set maximum shared memory size (requested ",
                             sharedMemSize,
                             " bytes), try lowering tile_size.");
                }
                integrateTSDFKernel<<<numBlocks, DEFAULT_BLOCK_DIM, sharedMemSize, stream>>>(
                    scalar_t(truncationMargin),
                    imageWidth,
                    imageHeight,
                    hasFeatures,
                    hasWeights,
                    projMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    invProjMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    worldToCamMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    camToWorldMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    depthImages.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    featureImages.packed_accessor64<feature_t, 4, torch::RestrictPtrTraits>(),
                    weightImages.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    baseGrid.deviceAccessor(),
                    unionGrid.deviceAccessor(),
                    tsdf.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                    weights.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                    features.packed_accessor64<feature_t, 2, torch::RestrictPtrTraits>(),
                    outTsdf.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                    outWeights.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                    outFeatures.packed_accessor64<feature_t, 2, torch::RestrictPtrTraits>());
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            });
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);

    return {unionGrid.jaggedTensor(outTsdf),
            unionGrid.jaggedTensor(outWeights),
            unionGrid.jaggedTensor(outFeatures)};
}

/// @brief Run `integrateShellKernel` in place against caller-owned
///        sidecar tensors (tsdf / weights / features) whose layout
///        already matches `liveGrid`. This is the kernel-dispatch
///        path used by `integrateTSDFBatchImpl`:
///        `PersistentTSDFState::growFromGrid` has already reallocated
///        + injected the sidecars (or no-op'd on overlap-only shell),
///        so the kernel only needs to read-modify-write the shell's
///        voxels. No alloc, no inject-pass.
///
/// Unlike `doIntegrate`, this updates only the shell's voxels, so
/// visible voxels outside this frame's truncation shell are not
/// carved toward +1.
void
doIntegrateShellInPlace(const float truncationMargin,
                        const torch::Tensor &depthImages,
                        const torch::Tensor &featureImages,
                        const torch::Tensor &weightImages,
                        const torch::Tensor &projectionMatrices,
                        const torch::Tensor &invProjectionMatrices,
                        const torch::Tensor &camToWorldMatrices,
                        const torch::Tensor &worldToCamMatrices,
                        const GridBatchData &liveGrid,
                        const GridBatchData &shellGrid,
                        torch::Tensor &tsdf,
                        torch::Tensor &weights,
                        torch::Tensor &features) {
    const c10::cuda::CUDAGuard device_guard(tsdf.device());

    const int64_t batchSize   = depthImages.size(0);
    const int64_t imageHeight = depthImages.size(1);
    const int64_t imageWidth  = depthImages.size(2);
    const int64_t featureDim  = features.size(-1);
    const bool hasFeatures    = featureDim > 0;
    const bool hasWeights     = weightImages.size(0) > 0;

    AT_DISPATCH_V2(
        tsdf.scalar_type(),
        "integrateTSDFShellInPlace",
        AT_WRAP([&]() {
            using shared_scalar_t              = at::opmath_type<scalar_t>;
            using SharedMat3T                  = nanovdb::math::Mat3<shared_scalar_t>;
            using SharedMat4T                  = nanovdb::math::Mat4<shared_scalar_t>;
            constexpr uint64_t VOXELS_PER_LEAF = nanovdb::OnIndexTree::LeafNodeType::NUM_VALUES;
            const auto sharedMemSize =
                2 * batchSize * sizeof(SharedMat3T) + 2 * batchSize * sizeof(SharedMat4T);

            const auto dtype                = tsdf.scalar_type();
            const auto projMatsCasted       = projectionMatrices.to(dtype);
            const auto invProjMatsCasted    = invProjectionMatrices.to(dtype);
            const auto camToWorldMatsCasted = camToWorldMatrices.to(dtype);
            const auto worldToCamMatsCasted = worldToCamMatrices.to(dtype);

            at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream(tsdf.device().index());

            DISPATCH_FEATURE_TYPE([&]() {
                const auto numShellLeaves   = shellGrid.totalLeaves();
                const auto numSharedScalars = 2 * batchSize * 3 * 3 + 2 * batchSize * 4 * 4;
                const auto integrateProblemSize =
                    std::max(numShellLeaves * VOXELS_PER_LEAF, uint64_t(numSharedScalars));
                const auto integrateBlocks = GET_BLOCKS(integrateProblemSize, DEFAULT_BLOCK_DIM);

                if (cudaFuncSetAttribute(integrateShellKernel<scalar_t, feature_t>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         sharedMemSize) != cudaSuccess) {
                    AT_ERROR("Failed to set maximum shared memory size (requested ",
                             sharedMemSize,
                             " bytes), try lowering tile_size.");
                }

                // `integrateShellKernel` reads-modifies-writes
                // `outTsdf / outWeights / outFeatures`, and here we
                // pass the state tensors as both input and output.
                // That's correct: for each shell voxel the kernel
                // reads the current (accumulated) (tsdf, weight)
                // value, computes the new weighted average with this
                // frame's depth observation, and writes the result
                // back -- a classic in-place running-mean update.
                integrateShellKernel<<<integrateBlocks, DEFAULT_BLOCK_DIM, sharedMemSize, stream>>>(
                    scalar_t(truncationMargin),
                    imageWidth,
                    imageHeight,
                    hasFeatures,
                    hasWeights,
                    projMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    invProjMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    worldToCamMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    camToWorldMatsCasted.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    depthImages.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    featureImages.packed_accessor64<feature_t, 4, torch::RestrictPtrTraits>(),
                    weightImages.packed_accessor64<scalar_t, 3, torch::RestrictPtrTraits>(),
                    shellGrid.deviceAccessor(),
                    liveGrid.deviceAccessor(),
                    tsdf.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                    weights.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                    features.packed_accessor64<feature_t, 2, torch::RestrictPtrTraits>());
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            });
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
getCameraMatrices(const torch::Tensor &projectionMatrices,
                  const torch::Tensor &camToWorldMatrices) {
    // Maybe make a copy to store the matrices in float32 if they are passed in as float16
    // This is to ensure better numerical stability during the inverse operation
    // and because the inverse operation is not supported for float16 in PyTorch
    torch::Tensor projectionMats = projectionMatrices;
    torch::Tensor camToWorldMats = camToWorldMatrices;
    if (projectionMatrices.scalar_type() == torch::kFloat16) {
        projectionMats = projectionMatrices.to(torch::kFloat32);
    }
    if (camToWorldMatrices.scalar_type() == torch::kFloat16) {
        camToWorldMats = camToWorldMatrices.to(torch::kFloat32);
    }

    const torch::Tensor worldToCamMats    = torch::inverse(camToWorldMats);
    const torch::Tensor invProjectionMats = torch::inverse(projectionMats);

    const auto dtype = projectionMatrices.scalar_type();
    return {projectionMats.to(dtype),
            invProjectionMats.to(dtype),
            camToWorldMats.to(dtype),
            worldToCamMats.to(dtype)};
}

void
checkInputTypes(const JaggedTensor &tsdf,
                const JaggedTensor &weights,
                const std::optional<JaggedTensor> &features,
                const torch::Tensor &depthImages,
                const std::optional<torch::Tensor> &featureImages,
                const std::optional<torch::Tensor> &weightImages,
                const torch::Tensor &projectionMatrices,
                const torch::Tensor &camToWorldMatrices) {
    // We support a few different scalar types for the TSDF, weights, and depth images, and
    // features
    //  - The weights, TSDF, and depth images must all have the same scalar type and be one of
    //    float64, float32, or float16.
    //  - The features must have the same scalar type as the TSDF, or be uint8 (since this is such a
    //    common case for colors).

    // Step 0. Check that TSDf/weights/depthImages all have the same scalar type
    //         and that type is a floating point type
    const auto dtype = tsdf.scalar_type();
    TORCH_CHECK_TYPE(dtype == torch::kFloat32 || dtype == torch::kFloat64 ||
                         dtype == torch::kFloat16,
                     "TSDF values must be of type float32, float64, or float16, but got ",
                     dtype);
    TORCH_CHECK_TYPE(weights.scalar_type() == dtype,
                     "Weights must be of the same type as TSDF values, but got weights.dtype =",
                     weights.scalar_type(),
                     " and tsdf.dtype = ",
                     dtype);
    TORCH_CHECK_TYPE(
        depthImages.scalar_type() == dtype,
        "Depth images must be of the same type as TSDF values, but got depth_images.dtype =",
        depthImages.scalar_type(),
        " and tsdf.dtype = ",
        dtype);

    // Step 1. If the user passes in features, check that their scalar type is either the same
    //         as the TSDF values or uint8 (which is common for RGB colors).
    if (features.has_value()) {
        TORCH_CHECK_TYPE(features.value().scalar_type() == dtype ||
                             features.value().scalar_type() == torch::kUInt8,
                         "Features must be of the same type as TSDF values or uint8, but got "
                         "features.dtype = ",
                         features.value().scalar_type(),
                         " and tsdf.dtype = ",
                         dtype);
        TORCH_CHECK_TYPE(featureImages.has_value(),
                         "Feature images must be provided if features are provided.");
        TORCH_CHECK_TYPE(featureImages.value().scalar_type() == features.value().scalar_type(),
                         "Feature images must be of the same type as features, but got "
                         "feature_images.dtype = ",
                         featureImages.value().scalar_type(),
                         " and features.dtype = ",
                         features.value().scalar_type());
    }
    if (weightImages.has_value()) {
        TORCH_CHECK_TYPE(weightImages.value().scalar_type() == dtype,
                         "Weight images must be of the same type as TSDF values, but got "
                         "weight_images.dtype = ",
                         weightImages.value().scalar_type(),
                         " and tsdf.dtype = ",
                         dtype);
    }

    // Step 3. Check that the projection matrices and camera-to-world matrices
    //         have the same scalar type as the TSDF values
    TORCH_CHECK_TYPE(projectionMatrices.scalar_type() == dtype,
                     "Projection matrices must be of the same type as TSDF values, but got "
                     "projection_matrices.dtype = ",
                     projectionMatrices.scalar_type(),
                     " and tsdf.dtype = ",
                     dtype);
    TORCH_CHECK_TYPE(camToWorldMatrices.scalar_type() == dtype,
                     "Camera-to-world matrices must be of the same type as TSDF values, but "
                     "got cam_to_world_matrices.dtype = ",
                     camToWorldMatrices.scalar_type(),
                     " and tsdf.dtype = ",
                     dtype);
}

void
checkInputDevices(const GridBatchData &grid,
                  const JaggedTensor &tsdf,
                  const JaggedTensor &weights,
                  const std::optional<JaggedTensor> &features,
                  const torch::Tensor &depthImages,
                  const std::optional<torch::Tensor> &featureImages,
                  const std::optional<torch::Tensor> &weightImages,
                  const torch::Tensor &projectionMatrices,
                  const torch::Tensor &camToWorldMatrices) {
    // The kernels dereference every input directly, so a tensor on another
    // device would be read through a foreign pointer instead of failing.
    const auto check = [&](const torch::Tensor &t, const char *name) {
        TORCH_CHECK_VALUE(t.device() == grid.device(),
                          name,
                          " must be on the grid's device (",
                          grid.device(),
                          "), but got ",
                          t.device());
    };
    check(tsdf.jdata(), "tsdf");
    check(weights.jdata(), "weights");
    if (features.has_value()) {
        check(features.value().jdata(), "features");
    }
    check(depthImages, "depth_images");
    if (featureImages.has_value()) {
        check(featureImages.value(), "feature_images");
    }
    if (weightImages.has_value()) {
        check(weightImages.value(), "weight_images");
    }
    check(projectionMatrices, "projection_matrices");
    check(camToWorldMatrices, "cam_to_world_matrices");
}

void
checkInputSizes(const GridBatchData &grid,
                const JaggedTensor &tsdf,
                const JaggedTensor &weights,
                const std::optional<JaggedTensor> &features,
                const torch::Tensor &depthImages,
                const std::optional<torch::Tensor> &featureImages,
                const std::optional<torch::Tensor> &weightImages,
                const torch::Tensor &projectionMatrices,
                const torch::Tensor &camToWorldMatrices) {
    // Step 0. Check that the input tensors have the correct dimensions
    TORCH_CHECK_VALUE(depthImages.dim() == 3 || depthImages.dim() == 4,
                      "Depth images must be of shape (batch_size, image_height, image_width) or "
                      "(batch_size, image_height, image_width, 1), but got ",
                      depthImages.sizes());
    TORCH_CHECK_VALUE(projectionMatrices.dim() == 3 && projectionMatrices.size(1) == 3 &&
                          projectionMatrices.size(2) == 3,
                      "Projection matrices must be of shape (batch_size, 3, 3), but got ",
                      projectionMatrices.sizes());
    TORCH_CHECK_VALUE(camToWorldMatrices.dim() == 3 && camToWorldMatrices.size(1) == 4 &&
                          camToWorldMatrices.size(2) == 4,
                      "Camera-to-world matrices must be of shape (batch_size, 4, 4), but got ",
                      camToWorldMatrices.sizes());
    TORCH_CHECK_VALUE(
        tsdf.rdim() == 1, "TSDF must be a 1D tensor, but got element dimension", tsdf.esizes());
    TORCH_CHECK_VALUE(weights.rdim() == 1,
                      "Weights must be a 1D tensor, but got element dimension",
                      weights.esizes());
    if (features.has_value()) {
        TORCH_CHECK_VALUE(features.value().rdim() == 2,
                          "Features must be a 2D tensor, but got element dimension",
                          features.value().esizes());
        TORCH_CHECK_VALUE(featureImages.has_value(),
                          "Feature images must be provided if features are provided.");
        TORCH_CHECK_VALUE(featureImages.value().dim() == 4 &&
                              featureImages.value().size(3) == features.value().rsize(1),
                          "Feature images must be of shape (batch_size, image_height, "
                          "image_width, num_features), but got ",
                          featureImages.value().sizes());
    }

    if (weightImages.has_value()) {
        TORCH_CHECK_VALUE(weightImages.value().dim() == 3 || weightImages.value().dim() == 4,
                          "Weight images must be of shape (batch_size, image_height, "
                          "image_width) or (batch_size, image_height, image_width, 1), but got ",
                          weightImages.value().sizes());
        TORCH_CHECK_VALUE(weightImages.value().size(0) == depthImages.size(0),
                          "Weight images must have the same batch size as depth images, but got "
                          "weight_images.size(0) = ",
                          weightImages.value().size(0),
                          " and depth_images.size(0) = ",
                          depthImages.size(0));
        TORCH_CHECK_VALUE(weightImages.value().size(1) == depthImages.size(1),
                          "Weight images must have the same height as depth images, but got "
                          "weight_images.size(1) = ",
                          weightImages.value().size(1),
                          " and depth_images.size(1) = ",
                          depthImages.size(1));
        TORCH_CHECK_VALUE(weightImages.value().size(2) == depthImages.size(2),
                          "Weight images must have the same width as depth images, but got "
                          "weight_images.size(2) = ",
                          weightImages.value().size(2),
                          " and depth_images.size(2) = ",
                          depthImages.size(2));
        if (weightImages.value().dim() == 4) {
            TORCH_CHECK_VALUE(weightImages.value().size(3) == 1,
                              "Weight images must have a last dimension of size 1, but got "
                              "weight_images.size(3) = ",
                              weightImages.value().size(3));
        }
    }
    // Step 1. Check that the batch size of the grid matches the batch size of the other tensors
    const int64_t batchSize = grid.batchSize();
    TORCH_CHECK(batchSize == tsdf.num_tensors(),
                "Batch size of grid (",
                batchSize,
                ") must match the number of tensors in tsdf (",
                tsdf.num_tensors(),
                ")");
    TORCH_CHECK(batchSize == weights.num_tensors(),
                "Batch size of grid (",
                batchSize,
                ") must match the number of tensors in weights (",
                weights.num_tensors(),
                ")");
    TORCH_CHECK(batchSize == depthImages.size(0),
                "Batch size of grid (",
                batchSize,
                ") must match the batch size (dim 0) of depth images (",
                depthImages.size(0),
                ")");
    TORCH_CHECK(batchSize == projectionMatrices.size(0),
                "Batch size of grid (",
                batchSize,
                ") must match the batch size (dim 0) of projection matrices (",
                projectionMatrices.size(0),
                ")");
    TORCH_CHECK(batchSize == camToWorldMatrices.size(0),
                "Batch size of grid (",
                batchSize,
                ") must match the batch size (dim 0) of camera-to-world matrices (",
                camToWorldMatrices.size(0),
                ")");
    if (features.has_value()) {
        TORCH_CHECK(batchSize == features.value().num_tensors(),
                    "Batch size of grid (",
                    batchSize,
                    ") must match the number of tensors in features (",
                    features.value().num_tensors(),
                    ")");
        TORCH_CHECK(featureImages.has_value(),
                    "Feature images must be provided if features are provided.");
        TORCH_CHECK(batchSize == featureImages.value().size(0),
                    "Batch size of grid (",
                    batchSize,
                    ") must match the batch size (dim 0) of feature images (",
                    featureImages.value().size(0),
                    ")");
    }

    // Step 2. Check that the feature depth images have the right shape
    //         and that the depth images are either 3D or 4D tensors with the last dimension being 1
    //         (which is the case for single-channel depth images)
    const int64_t imageHeight = depthImages.size(1);
    const int64_t imageWidth  = depthImages.size(2);
    if (depthImages.dim() == 4) {
        TORCH_CHECK(
            depthImages.dim() == 4 && depthImages.size(1) == imageHeight &&
                depthImages.size(2) == imageWidth && depthImages.size(3) == 1,
            "Depth images must be of shape (batch_size, image_height, image_width, 1), but got ",
            depthImages.sizes());
    } else {
        TORCH_CHECK(depthImages.dim() == 3 && depthImages.size(1) == imageHeight &&
                        depthImages.size(2) == imageWidth,
                    "Depth images must be of shape (batch_size, image_height, image_width), but "
                    "got ",
                    depthImages.sizes());
    }
    if (featureImages.has_value()) {
        const auto &featureImage = featureImages.value();
        TORCH_CHECK(featureImage.dim() == 4 && featureImage.size(0) == batchSize &&
                        featureImage.size(1) == imageHeight && featureImage.size(2) == imageWidth,
                    "Feature images must be of shape (batch_size, image_height, image_width, "
                    "num_features), but got ",
                    featureImage.sizes());
    }

    // Step 3. Check that the projection matrices and camera-to-world matrices
    //         have the right sizes
    TORCH_CHECK(projectionMatrices.size(1) == 3 && projectionMatrices.size(2) == 3,
                "Projection matrices must be of shape (batch_size, 3, 3), but got ",
                projectionMatrices.sizes());
    TORCH_CHECK(camToWorldMatrices.size(1) == 4 && camToWorldMatrices.size(2) == 4,
                "Camera-to-world matrices must be of shape (batch_size, 4, 4), but got ",
                camToWorldMatrices.sizes());

    // Step 4. Check that the TSDF and weights have the same number of elements and match the total
    // number of voxels in the grid
    TORCH_CHECK(tsdf.rsize(0) == grid.totalVoxels(),
                "tsdf must have the same number of elements as voxels in the input grid, but got ",
                "tsdf.rsize(0) = ",
                tsdf.rsize(0),
                " and grid.total_voxels = ",
                grid.totalVoxels());
    TORCH_CHECK(
        weights.rsize(0) == grid.totalVoxels(),
        "weights must have the same number of elements as voxels in the input grid, but got ",
        "tsdf.rsize(0) = ",
        weights.rsize(0),
        " and grid.total_voxels = ",
        grid.totalVoxels());
    if (features.has_value()) {
        TORCH_CHECK(features.value().rsize(0) == grid.totalVoxels(),
                    "features must have the same number of elements as voxels in the input grid, "
                    "but got ",
                    "features.rsize(0) = ",
                    features.value().rsize(0),
                    " and grid.total_voxels = ",
                    grid.totalVoxels());
    }
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor, JaggedTensor>
integrateTSDFImpl(const c10::intrusive_ptr<GridBatchData> grid,
                  const double truncationMargin,
                  const torch::Tensor &projectionMatrices,
                  const torch::Tensor &camToWorldMatrices,
                  const JaggedTensor &tsdf,
                  const JaggedTensor &weights,
                  const std::optional<JaggedTensor> &features,
                  const torch::Tensor &depthImages,
                  const std::optional<torch::Tensor> &featureImages,
                  const std::optional<torch::Tensor> &weightImages) {
    checkInputDevices(*grid,
                      tsdf,
                      weights,
                      features,
                      depthImages,
                      featureImages,
                      weightImages,
                      projectionMatrices,
                      camToWorldMatrices);
    const at::cuda::OptionalCUDAGuard device_guard(device_of(tsdf.jdata()));
    // Check that the input tensors have the correct dimensions and types
    checkInputTypes(tsdf,
                    weights,
                    features,
                    depthImages,
                    featureImages,
                    weightImages,
                    projectionMatrices,
                    camToWorldMatrices);
    checkInputSizes(*grid,
                    tsdf,
                    weights,
                    features,
                    depthImages,
                    featureImages,
                    weightImages,
                    projectionMatrices,
                    camToWorldMatrices);

    // If you passed in depth images with a channel dimension, squeeze it out
    const torch::Tensor squeezedDepthImages =
        depthImages.dim() == 4 ? depthImages.squeeze(-1) : depthImages;

    // Same squeeze for the optional per-pixel fusion weights. These bound the point grid in step 2
    // as well as the integration in step 3, so they have to be resolved up front.
    const auto weightImagesValue = weightImages.has_value()
                                       ? weightImages.value()
                                       : torch::empty({0, 0, 0}, squeezedDepthImages.options());
    const auto weightImagesSqueezed =
        weightImagesValue.dim() == 4 ? weightImagesValue.squeeze(-1) : weightImagesValue;

    // Step 0: Inverse camera and projection matrices (using float32 precision for stability if
    // the inputs are float16). We need to compute the inverse of the camera-to-world matrices
    // and the projection matrices to unproject the depth maps to 3D points.
    const auto [projectionMats, invProjectionMats, camToWorldMats, worldToCamMats] =
        getCameraMatrices(projectionMatrices, camToWorldMatrices);

    // Step 1: Unproject the depth maps to 3D points.
    //
    // For fp16 inputs we promote the unprojected point cloud to fp32
    // before handing it to `buildPointGrid` because `pointsToIjk`
    // quantises in the caller's dtype -- and fp16 at room-scale
    // magnitudes (5-15 m) has ~0.3-1 mm ULP, which at 5 mm voxels is a
    // nontrivial fraction of a voxel. In practice this was producing
    // 5-20% *more* active voxels for fp16 workloads than fp32
    // (different boundary points rounded to different voxels),
    // partially cancelling the fp16 sidecar memory win. Promoting the
    // ~H*W points to fp32 for the one-shot quantisation adds a few MB
    // of transient memory and no measurable wall time; keeping the
    // sidecar tensors (tsdf / weight / features) in fp16 retains the
    // ~2x GB savings that motivated the fp16 path in the first place.
    const torch::Tensor unprojectedPointsNative = unprojectDepthMapToPoints(
        squeezedDepthImages, projectionMats, invProjectionMats, camToWorldMats);
    const torch::Tensor unprojectedPoints = unprojectedPointsNative.scalar_type() == torch::kHalf
                                                ? unprojectedPointsNative.to(torch::kFloat32)
                                                : unprojectedPointsNative;

    // Step 2: Build union grid from the unprojected points that fusion can use (weight > 0)
    // and merge it with the old grid
    const auto pointGrid =
        buildPointGrid(truncationMargin, unprojectedPoints, weightImagesSqueezed, *grid);
    const auto unionGrid = ops::mergeGrids(*pointGrid, *grid);

    // Features are optional. If you don't pass them in, we will use placeholder values which are
    // just empty tensors.
    const auto [featuresValue, featureImagesValue] = [&]() {
        if (features.has_value()) {
            TORCH_CHECK(featureImages.has_value(),
                        "Feature images must be provided if features are provided.");
            return std::make_tuple(features.value(), featureImages.value());
        } else {
            TORCH_CHECK(!featureImages.has_value(),
                        "Feature images must not be provided if features are not provided.");
            const torch::TensorOptions opts              = squeezedDepthImages.options();
            const torch::Tensor placeholderFeatureImages = torch::empty({0, 0, 0, 0}, opts);
            const fvdb::JaggedTensor placeholderFeatures = torch::empty({0, 0}, opts);
            return std::make_tuple(placeholderFeatures, placeholderFeatureImages);
        }
    }();

    // Step 3: Integrate weights, tsdf values, and features into every
    // visible voxel of the union grid, carrying forward values from the
    // base grid.
    const auto [outTsdf, outWeights, outFeatures] = doIntegrate(truncationMargin,
                                                                squeezedDepthImages,
                                                                featureImagesValue,
                                                                weightImagesSqueezed,
                                                                projectionMats,
                                                                invProjectionMats,
                                                                camToWorldMats,
                                                                worldToCamMats,
                                                                *unionGrid,
                                                                *grid,
                                                                tsdf,
                                                                weights,
                                                                featuresValue);
    return {unionGrid, outTsdf, outWeights, outFeatures};
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor>
integrateTSDF(const c10::intrusive_ptr<GridBatchData> grid,
              const double truncationMargin,
              const torch::Tensor &projectionMatrices,
              const torch::Tensor &camToWorldMatrices,
              const JaggedTensor &tsdf,
              const JaggedTensor &weights,
              const torch::Tensor &depthImages,
              const std::optional<torch::Tensor> &weightImages) {
    TORCH_CHECK_NOT_IMPLEMENTED(grid->device().is_cuda(),
                                "TSDF integration not implemented on the CPU.");
    const auto [unionGrid, outTsdf, outWeights, outFeatures] = integrateTSDFImpl(grid,
                                                                                 truncationMargin,
                                                                                 projectionMatrices,
                                                                                 camToWorldMatrices,
                                                                                 tsdf,
                                                                                 weights,
                                                                                 std::nullopt,
                                                                                 depthImages,
                                                                                 std::nullopt,
                                                                                 weightImages);
    return {unionGrid, outTsdf, outWeights};
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor, JaggedTensor>
integrateTSDFWithFeatures(const c10::intrusive_ptr<GridBatchData> grid,
                          const double truncationMargin,
                          const torch::Tensor &projectionMatrices,
                          const torch::Tensor &camToWorldMatrices,
                          const JaggedTensor &tsdf,
                          const JaggedTensor &features,
                          const JaggedTensor &weights,
                          const torch::Tensor &depthImages,
                          const torch::Tensor &featureImages,
                          const std::optional<torch::Tensor> &weightImages) {
    TORCH_CHECK_NOT_IMPLEMENTED(grid->device().is_cuda(),
                                "TSDF integration not implemented on the CPU.");
    return integrateTSDFImpl(grid,
                             truncationMargin,
                             projectionMatrices,
                             camToWorldMatrices,
                             tsdf,
                             weights,
                             features,
                             depthImages,
                             featureImages,
                             weightImages);
}

// -------------------------------------------------------------------------
// Batched depth-image TSDF integration.
//
// Integrates N frames in order, still growing the topology once per
// frame. With free-space carving, each frame is one `integrateTSDFImpl`
// step, so the result equals N sequential `integrateTSDF` calls. Without
// it, a `PersistentTSDFState` holds the accumulator: each frame merges
// its truncation shell into the live grid (reallocating and carrying the
// sidecars forward) and then updates the shell's voxels in place. The
// unit tests check both against sequential integration. The saving over
// N separate calls is per-call overhead and the Python round trips, not
// topology builds.
// -------------------------------------------------------------------------

namespace {

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor, JaggedTensor>
integrateTSDFBatchImpl(const c10::intrusive_ptr<GridBatchData> grid,
                       const double truncationMargin,
                       const torch::Tensor &projectionMatrices,
                       const torch::Tensor &camToWorldMatrices,
                       const JaggedTensor &tsdf,
                       const JaggedTensor &weights,
                       const std::optional<JaggedTensor> &features,
                       const torch::Tensor &depthImages,
                       const std::optional<torch::Tensor> &featureImages,
                       const std::optional<torch::Tensor> &weightImages,
                       const bool carveFreeSpace) {
    // Validate devices before anything else touches the inputs; this covers
    // both carving modes, including the unprojection in the shell-only path.
    checkInputDevices(*grid,
                      tsdf,
                      weights,
                      features,
                      depthImages,
                      featureImages,
                      weightImages,
                      projectionMatrices,
                      camToWorldMatrices);
    const at::cuda::OptionalCUDAGuard device_guard(device_of(tsdf.jdata()));

    TORCH_CHECK_VALUE(grid->batchSize() == 1,
                      "integrateTSDFBatch requires a single-scene grid "
                      "(batchSize = 1); got batchSize = ",
                      grid->batchSize(),
                      ". The N dimension is carried on depthImages.size(0).");

    // Squeeze the optional trailing channel dim on depth / weight images
    // so downstream code sees a uniform [N, H, W] shape.
    const torch::Tensor depthImagesSqueezed =
        depthImages.dim() == 4 ? depthImages.squeeze(-1) : depthImages;
    const int64_t N = depthImagesSqueezed.size(0);
    TORCH_CHECK_VALUE(N > 0, "depthImages must have at least one frame");
    TORCH_CHECK_VALUE(projectionMatrices.size(0) == N,
                      "projectionMatrices frame count (",
                      projectionMatrices.size(0),
                      ") must equal depth-image frame count (",
                      N,
                      ")");
    TORCH_CHECK_VALUE(camToWorldMatrices.size(0) == N,
                      "camToWorldMatrices frame count (",
                      camToWorldMatrices.size(0),
                      ") must equal depth-image frame count (",
                      N,
                      ")");

    // Feature / weight-image validation (same convention as
    // `integrateTSDFImpl` so per-frame slices pass its checks).
    const bool hasFeatureImages = features.has_value();
    if (hasFeatureImages) {
        TORCH_CHECK(featureImages.has_value(),
                    "Feature images must be provided if features are provided.");
        TORCH_CHECK_VALUE(featureImages.value().size(0) == N,
                          "featureImages frame count (",
                          featureImages.value().size(0),
                          ") must equal depth-image frame count (",
                          N,
                          ")");
    } else {
        TORCH_CHECK(!featureImages.has_value(),
                    "Feature images must not be provided if features are not provided.");
    }
    const bool hasPerFrameWeightImages =
        weightImages.has_value() && weightImages.value().size(0) == N;
    if (weightImages.has_value()) {
        TORCH_CHECK_VALUE(hasPerFrameWeightImages,
                          "weightImages frame count (",
                          weightImages.value().size(0),
                          ") must equal depth-image frame count (",
                          N,
                          ")");
    }

    // Each input carries all N frames in one tensor, so checking frame 0's
    // slices validates every frame's shapes and dtypes.
    const auto firstFrame = [](const std::optional<torch::Tensor> &t) {
        return t.has_value() ? std::make_optional(t.value().narrow(0, 0, 1)) : std::nullopt;
    };
    checkInputTypes(tsdf,
                    weights,
                    features,
                    depthImages.narrow(0, 0, 1),
                    firstFrame(featureImages),
                    firstFrame(weightImages),
                    projectionMatrices.narrow(0, 0, 1),
                    camToWorldMatrices.narrow(0, 0, 1));
    checkInputSizes(*grid,
                    tsdf,
                    weights,
                    features,
                    depthImages.narrow(0, 0, 1),
                    firstFrame(featureImages),
                    firstFrame(weightImages),
                    projectionMatrices.narrow(0, 0, 1),
                    camToWorldMatrices.narrow(0, 0, 1));

    const auto frame = [](const std::optional<torch::Tensor> &t, int64_t i) {
        return t.has_value() ? std::make_optional(t.value().narrow(0, i, 1)) : std::nullopt;
    };

    if (carveFreeSpace) {
        // Each frame is one `integrateTSDFImpl` step, so N frames equal N
        // sequential `integrateTSDF` calls.
        c10::intrusive_ptr<GridBatchData> accumGrid = grid;
        JaggedTensor accumTsdf                      = tsdf;
        JaggedTensor accumWeights                   = weights;
        std::optional<JaggedTensor> accumFeatures   = features;
        for (int64_t i = 0; i < N; ++i) {
            auto [g, t, w, f] = integrateTSDFImpl(accumGrid,
                                                  truncationMargin,
                                                  projectionMatrices.narrow(0, i, 1),
                                                  camToWorldMatrices.narrow(0, i, 1),
                                                  accumTsdf,
                                                  accumWeights,
                                                  accumFeatures,
                                                  depthImages.narrow(0, i, 1),
                                                  frame(featureImages, i),
                                                  frame(weightImages, i));
            accumGrid         = g;
            accumTsdf         = t;
            accumWeights      = w;
            if (hasFeatureImages) {
                accumFeatures = f;
            }
        }
        return {accumGrid,
                accumTsdf,
                accumWeights,
                hasFeatureImages ? accumFeatures.value() : JaggedTensor()};
    }

    // Shell-only: a `PersistentTSDFState` holds the accumulator. Each frame
    // grows it by the frame's truncation shell (carrying values forward and
    // zero-filling new voxels), then updates the shell's voxels in place.
    auto featuresStart =
        hasFeatureImages ? std::make_optional(features.value().jdata()) : std::nullopt;
    PersistentTSDFState state(grid, tsdf.jdata(), weights.jdata(), featuresStart);

    for (int64_t i = 0; i < N; ++i) {
        const torch::Tensor depth_i   = depthImagesSqueezed.narrow(0, i, 1).contiguous();
        const torch::Tensor proj_i    = projectionMatrices.narrow(0, i, 1).contiguous();
        const torch::Tensor c2w_i     = camToWorldMatrices.narrow(0, i, 1).contiguous();
        const torch::Tensor featImg_i = hasFeatureImages
                                            ? featureImages.value().narrow(0, i, 1).contiguous()
                                            : torch::empty({0, 0, 0, 0}, depth_i.options());
        const torch::Tensor wImg_i    = hasPerFrameWeightImages
                                            ? weightImages.value().narrow(0, i, 1).contiguous()
                                            : torch::empty({0, 0, 0}, depth_i.options());

        // Rebuild camera matrices for this frame (same helper the
        // single-frame impl uses).
        const auto [projMats, invProjMats, c2wMats, w2cMats] = getCameraMatrices(proj_i, c2w_i);

        // Squeeze optional channel dim to keep the single-frame
        // conventions uniform.
        const torch::Tensor depth_i_sq = depth_i.dim() == 4 ? depth_i.squeeze(-1) : depth_i;
        const torch::Tensor wImg_i_sq  = wImg_i.dim() == 4 ? wImg_i.squeeze(-1) : wImg_i;

        // Unproject + build this frame's shell (identical to the
        // single-frame path; see `integrateTSDFImpl` for fp16
        // promote-for-quantise note).
        const torch::Tensor unprojectedNative =
            unprojectDepthMapToPoints(depth_i_sq, projMats, invProjMats, c2wMats);
        const torch::Tensor unprojected = unprojectedNative.scalar_type() == torch::kHalf
                                              ? unprojectedNative.to(torch::kFloat32)
                                              : unprojectedNative;
        const auto pointGrid =
            buildPointGrid(truncationMargin, unprojected, wImg_i_sq, state.grid());

        state.growFromGrid(*pointGrid);

        // Placeholder features tensor when features are disabled --
        // the integrate kernel still takes the argument via its
        // `hasFeatures` flag. Keep the size-matching invariant.
        torch::Tensor featuresRef = state.features();

        doIntegrateShellInPlace(truncationMargin,
                                depth_i_sq,
                                featImg_i,
                                wImg_i_sq,
                                projMats,
                                invProjMats,
                                c2wMats,
                                w2cMats,
                                state.grid(),
                                *pointGrid,
                                state.tsdf(),
                                state.weights(),
                                featuresRef);
    }

    c10::intrusive_ptr<GridBatchData> accumGrid = state.gridPtr();
    JaggedTensor accumTsdf                      = state.tsdfJagged();
    JaggedTensor accumWeights                   = state.weightsJagged();
    JaggedTensor accumFeatures = hasFeatureImages ? state.featuresJagged() : JaggedTensor();

    return {accumGrid, accumTsdf, accumWeights, accumFeatures};
}

} // anonymous namespace

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor>
integrateTSDFBatch(const c10::intrusive_ptr<GridBatchData> grid,
                   const double truncationMargin,
                   const torch::Tensor &projectionMatrices,
                   const torch::Tensor &camToWorldMatrices,
                   const JaggedTensor &tsdf,
                   const JaggedTensor &weights,
                   const torch::Tensor &depthImages,
                   const std::optional<torch::Tensor> &weightImages,
                   const bool carveFreeSpace) {
    TORCH_CHECK_NOT_IMPLEMENTED(grid->device().is_cuda(),
                                "TSDF integration not implemented on the CPU.");
    auto [unionGrid, outTsdf, outWeights, _unusedFeatures] =
        integrateTSDFBatchImpl(grid,
                               truncationMargin,
                               projectionMatrices,
                               camToWorldMatrices,
                               tsdf,
                               weights,
                               std::nullopt,
                               depthImages,
                               std::nullopt,
                               weightImages,
                               carveFreeSpace);
    return {unionGrid, outTsdf, outWeights};
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor, JaggedTensor>
integrateTSDFBatchWithFeatures(const c10::intrusive_ptr<GridBatchData> grid,
                               const double truncationMargin,
                               const torch::Tensor &projectionMatrices,
                               const torch::Tensor &camToWorldMatrices,
                               const JaggedTensor &tsdf,
                               const JaggedTensor &features,
                               const JaggedTensor &weights,
                               const torch::Tensor &depthImages,
                               const torch::Tensor &featureImages,
                               const std::optional<torch::Tensor> &weightImages,
                               const bool carveFreeSpace) {
    TORCH_CHECK_NOT_IMPLEMENTED(grid->device().is_cuda(),
                                "TSDF integration not implemented on the CPU.");
    return integrateTSDFBatchImpl(grid,
                                  truncationMargin,
                                  projectionMatrices,
                                  camToWorldMatrices,
                                  tsdf,
                                  weights,
                                  features,
                                  depthImages,
                                  featureImages,
                                  weightImages,
                                  carveFreeSpace);
}

} // namespace fvdb::detail::ops
