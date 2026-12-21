// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
// Native LiDAR / range-sensor TSDF integrator. Per-point thread walks
// the union grid via HDDA and updates (TSDF, weight, features) at each
// voxel within the truncation band (and optionally the free-space band)
// via lock-free atomicAdd in running-sum form.
//
// Pipeline:
//   1. Build topology: union of existing grid and truncation shell of
//      new points (via the shared `buildPointTruncationShell` primitive
//      that the depth integrator also uses).
//   2. Carry-forward kernel: copy the existing (tsdf, weights, features)
//      from the base grid onto the union grid unchanged (zero where the
//      voxel is new).
//   3. Ray-walk kernel: one thread per point. HDDA-walks active voxels
//      along the ray; within the truncation / free-space bands, does
//      atomicAdd updates on three zero-initialised accumulators that hold
//      only this call's samples (sum_w_sdf, sum_w, sum_w_feat).
//   4. Blend kernel: where sum_w > 0, blends the carried-forward values
//      with this call's sums, (old * old_w + sum_w_x) / (old_w + sum_w).
//      Voxels no ray touched keep their carried-forward values exactly.

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>
#include <fvdb/VoxelCoordTransform.h>
#include <fvdb/detail/ops/BuildMergedGrids.h>
#include <fvdb/detail/ops/BuildPointTruncationShell.h>
#include <fvdb/detail/ops/IntegrateTSDFFromPoints.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/cuda/Atomics.cuh>
#include <fvdb/detail/utils/cuda/GridDim.h>
#include <fvdb/detail/utils/nanovdb/HDDAIterators.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/Ray.h>

#include <ATen/OpMathType.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Half.h>
#include <torch/types.h>

#include <cuda_runtime.h>

#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace fvdb::detail::ops {

namespace {

using GridT                        = nanovdb::ValueOnIndex;
using LeafNodeType                 = nanovdb::NanoGrid<GridT>::LeafNodeType;
constexpr uint64_t VOXELS_PER_LEAF = nanovdb::NanoTree<GridT>::LeafNodeType::NUM_VALUES;

// -------------------------------------------------------------------------
// M1: carry-forward kernel.
//
// For each active voxel in the union grid, copy the base grid's (tsdf,
// weights, features) into the outputs if the voxel already exists there,
// otherwise write zero. Values are copied in their own dtype, so voxels no
// ray touches come out bit-identical to the input (the same carry-forward
// the depth integrator does), and a dirty mask built by comparing old and
// new weights sees them as unchanged.
//
// One fused pass writes every output. Doing this instead with ops::inject
// (zero-fill, then one leaf-mask copy per sidecar) measured slower end to
// end in an earlier version of this pipeline.
// -------------------------------------------------------------------------

template <typename ScalarDataType, typename FeatureDataType>
__global__ void
carryForwardBaseGridKernel(const fvdb::BatchGridAccessor baseGridAcc,
                           const fvdb::BatchGridAccessor unionGridAcc,
                           const bool hasFeatures,
                           const int64_t featureDim,
                           const fvdb::JaggedRAcc64<ScalarDataType, 1> tsdfAcc,
                           const fvdb::JaggedRAcc64<ScalarDataType, 1> weightsAcc,
                           const fvdb::JaggedRAcc64<FeatureDataType, 2> featuresAcc,
                           fvdb::TorchRAcc64<ScalarDataType, 1> outTsdfAcc,
                           fvdb::TorchRAcc64<ScalarDataType, 1> outWeightsAcc,
                           fvdb::TorchRAcc64<FeatureDataType, 2> outFeaturesAcc) {
    const uint64_t problemSize = unionGridAcc.totalLeaves() * VOXELS_PER_LEAF;
    for (uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < problemSize;
         idx += blockDim.x * gridDim.x) {
        const int64_t cumUnionLeafIdx   = static_cast<int64_t>(idx / VOXELS_PER_LEAF);
        const int64_t unionLeafVoxelIdx = static_cast<int64_t>(idx % VOXELS_PER_LEAF);
        const fvdb::JIdxType batchIdx   = unionGridAcc.leafBatchIndex(cumUnionLeafIdx);
        const int64_t unionLeafIdx      = cumUnionLeafIdx - unionGridAcc.leafOffset(batchIdx);

        const nanovdb::NanoGrid<GridT> *unionGrid = unionGridAcc.grid(batchIdx);
        const LeafNodeType &unionLeaf = unionGrid->tree().template getFirstNode<0>()[unionLeafIdx];
        const nanovdb::Coord ijk      = unionLeaf.offsetToGlobalCoord(unionLeafVoxelIdx);

        const int64_t unionWriteOffset =
            unionGridAcc.voxelOffset(batchIdx) +
            static_cast<int64_t>(unionLeaf.getValue(unionLeafVoxelIdx)) - 1;
        if (unionWriteOffset < unionGridAcc.voxelOffset(batchIdx)) {
            continue; // inactive slot
        }

        // Check if voxel exists in base grid.
        const nanovdb::NanoGrid<GridT> *baseGrid = baseGridAcc.grid(batchIdx);
        auto baseAcc                             = baseGrid->getAccessor();
        const bool inBase                        = baseAcc.isActive(ijk);

        if (inBase) {
            const int64_t baseOffset =
                baseGridAcc.voxelOffset(batchIdx) + static_cast<int64_t>(baseAcc.getValue(ijk)) - 1;
            outTsdfAcc[unionWriteOffset]    = tsdfAcc.data()[baseOffset];
            outWeightsAcc[unionWriteOffset] = weightsAcc.data()[baseOffset];
            if (hasFeatures) {
                for (int64_t d = 0; d < featureDim; ++d) {
                    outFeaturesAcc[unionWriteOffset][d] = featuresAcc.data()[baseOffset][d];
                }
            }
        } else {
            outTsdfAcc[unionWriteOffset]    = ScalarDataType(0);
            outWeightsAcc[unionWriteOffset] = ScalarDataType(0);
            if (hasFeatures) {
                for (int64_t d = 0; d < featureDim; ++d) {
                    outFeaturesAcc[unionWriteOffset][d] = FeatureDataType(0);
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// M2: ray-walk kernel.
//
// One thread per input point. Walks active voxels along the ray from
// sensor origin to (point + truncation along ray) via HDDALeafVoxelIterator
// over the union grid. For each active voxel, computes the signed
// distance along the ray from voxel centre to endpoint and decides
// whether to update it:
//   - behind endpoint by > truncation: skip (unknown state).
//   - within [-truncation, +truncation] of endpoint: write
//     clamped tsdf_normalised, weight = 1.
//   - in front of endpoint (free space) and `carveFreeSpace`:
//     write tsdf = +1, weight = 1.
//   - free-space without carving: skip.
// Updates go via atomicAdd on zero-initialised accumulators that hold
// only this call's samples; the sum form is what makes the concurrent
// updates lock-free. The accumulators use the op-math type of the
// sidecar dtype (float for fp16, double for fp64), so many rays per
// voxel don't lose precision.
// -------------------------------------------------------------------------

template <typename ScalarDataType,
          typename AccumT,
          typename FeatureDataType,
          typename FeatureAccumT>
__global__ void
rayWalkIntegrateKernel(const fvdb::BatchGridAccessor unionGridAcc,
                       const fvdb::JaggedRAcc64<AccumT, 2> pointsAcc,
                       const fvdb::TorchRAcc64<AccumT, 2> sensorOriginsAcc,
                       const bool hasFeatures,
                       const int64_t featureDim,
                       const fvdb::JaggedRAcc64<FeatureDataType, 2> pointFeaturesAcc,
                       const double truncationMargin,
                       const bool carveFreeSpace,
                       fvdb::TorchRAcc64<AccumT, 1> tsdfAccumAcc,
                       fvdb::TorchRAcc64<AccumT, 1> weightsAccumAcc,
                       fvdb::TorchRAcc64<FeatureAccumT, 2> featuresAccumAcc) {
    using MathT = at::opmath_type<ScalarDataType>;
    using Vec3T = nanovdb::math::Vec3<MathT>;
    using RayT  = nanovdb::math::Ray<MathT>;
    static_assert(std::is_same_v<AccumT, MathT>,
                  "points, origins and accumulators use the sidecar's op-math type");

    const int64_t totalPoints = pointsAcc.elementCount();
    const int64_t pointIdx    = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= totalPoints) {
        return;
    }

    const fvdb::JIdxType batchIdx = pointsAcc.batchIdx(pointIdx);

    // World-space ray from sensor origin to point endpoint. We use
    // static_cast rather than functional-cast syntax (`MathT(...)`)
    // because nvcc otherwise hits a most-vexing-parse corner on some
    // versions (interprets the inner expression as a parameter-name
    // declaration inside the Vec3T constructor).
    const Vec3T originWorld(static_cast<MathT>(sensorOriginsAcc[batchIdx][0]),
                            static_cast<MathT>(sensorOriginsAcc[batchIdx][1]),
                            static_cast<MathT>(sensorOriginsAcc[batchIdx][2]));
    const Vec3T endpointWorld(static_cast<MathT>(pointsAcc.data()[pointIdx][0]),
                              static_cast<MathT>(pointsAcc.data()[pointIdx][1]),
                              static_cast<MathT>(pointsAcc.data()[pointIdx][2]));
    Vec3T dirWorld         = endpointWorld - originWorld;
    const MathT rangeWorld = dirWorld.length();
    if (!isfinite(rangeWorld) || rangeWorld < MathT(1e-8)) {
        return; // non-finite point or degenerate zero-length ray
    }
    dirWorld = dirWorld / rangeWorld;

    // Ray parametrisation (in world space):
    //   t = 0 at origin, t = rangeWorld at endpoint.
    // We walk voxels over t in [0, rangeWorld + truncationMargin] when
    // carving free space, else [max(0, rangeWorld - truncationMargin),
    // rangeWorld + truncationMargin], so the walk never starts behind the
    // sensor.
    const MathT tTruncStart = rangeWorld - MathT(truncationMargin);
    const MathT tTruncEnd   = rangeWorld + MathT(truncationMargin);
    const MathT tWalkStart  = carveFreeSpace ? MathT(0) : nanovdb::math::Max(MathT(0), tTruncStart);
    const MathT tWalkEnd    = tTruncEnd;
    if (tWalkEnd <= tWalkStart) {
        return; // nothing to update
    }

    const RayT rayWorld(originWorld, dirWorld, tWalkStart, tWalkEnd);

    // The HDDA walk floors index-space positions into cells, so it walks
    // the dual (cell-corner) frame: fvdb voxels are centred on integer
    // ijk, and the dual transform shifts by half a voxel so voxel ijk
    // spans [ijk, ijk + 1). Same as the other fvdb ray ops. Both
    // transforms share the world-to-index scale, so ray t is unchanged.
    // The primal transform gives voxel-centre world positions below.
    const VoxelCoordTransform transform = unionGridAcc.primalTransform(batchIdx);
    const RayT rayVox                   = unionGridAcc.dualTransform(batchIdx).applyToRay(rayWorld);

    const nanovdb::NanoGrid<GridT> *grid = unionGridAcc.grid(batchIdx);
    auto acc                             = grid->getAccessor();
    const int64_t voxelOffsetBase        = unionGridAcc.voxelOffset(batchIdx);

    // HDDALeafVoxelIterator walks active leaf voxels of the sparse grid along the
    // ray, automatically skipping inactive regions. This is the sparse-
    // native "ray-walk" primitive fvdb exposes; the per-ray thread hits
    // only voxels that exist in the union grid. Free-space carving updates
    // voxels already in that grid and never adds topology.
    fvdb::HDDALeafVoxelIterator<decltype(acc), MathT> it(rayVox, acc);
    while (it.isValid()) {
        const nanovdb::Coord voxIjk = it->first;
        ++it;

        // World-space signed distance: Euclidean range-difference
        // from sensor origin, ||P - O|| - ||V - O||. Positive = voxel
        // is closer to origin than the surface point (free space);
        // negative = voxel is farther than the surface (unknown /
        // behind). This matches the VDBFusion / canonical-TSDF
        // convention.
        //
        // Using the along-ray projection (toVox . dir) would bias
        // mesh extraction outward for voxels near but not on the ray
        // -- HDDA includes voxel centres that are off-ray by up to
        // sqrt(3)/2 * voxel_size, so the off-ray bias is ~1 voxel.
        // The Euclidean-range form has no such bias.
        //
        // fvdb's convention treats voxel values as stored AT integer
        // ijk coordinates (same as the existing depth integrator in
        // IntegrateTSDF.cu:204-206); no +0.5 shift.
        const Vec3T voxPosWorld = transform.applyInv<MathT>(static_cast<MathT>(voxIjk[0]),
                                                            static_cast<MathT>(voxIjk[1]),
                                                            static_cast<MathT>(voxIjk[2]));
        const Vec3T toVox       = voxPosWorld - originWorld;
        const MathT rangeToVox  = toVox.length();
        const MathT sdfWorld    = rangeWorld - rangeToVox;

        // Classify the voxel.
        MathT tsdfClamped;
        if (sdfWorld > MathT(truncationMargin)) {
            if (!carveFreeSpace) {
                continue;
            }
            tsdfClamped = MathT(1);
        } else if (sdfWorld < -MathT(truncationMargin)) {
            continue; // unknown region behind the endpoint
        } else {
            tsdfClamped = sdfWorld / MathT(truncationMargin);
        }

        // Look up the voxel's write offset. isActive was already
        // checked inside HDDA so getValue is safe.
        const int64_t writeOffset =
            voxelOffsetBase + static_cast<int64_t>(acc.getValue(voxIjk)) - 1;

        // `atomAdd` (from Atomics.cuh) is the fvdb wrapper that
        // handles both hardware-native (float / double / at::Half on
        // sm_70+) and CAS-loop-based atomic adds on all supported
        // dtypes -- including the half-precision path that plain
        // `atomicAdd(c10::Half*, ...)` doesn't resolve.
        constexpr MathT kSampleWeight = MathT(1);
        atomAdd(&tsdfAccumAcc[writeOffset], static_cast<AccumT>(tsdfClamped * kSampleWeight));
        atomAdd(&weightsAccumAcc[writeOffset], static_cast<AccumT>(kSampleWeight));
        if (hasFeatures) {
            for (int64_t d = 0; d < featureDim; ++d) {
                const FeatureAccumT featVal =
                    static_cast<FeatureAccumT>(pointFeaturesAcc.data()[pointIdx][d]);
                atomAdd(&featuresAccumAcc[writeOffset][d],
                        static_cast<FeatureAccumT>(featVal *
                                                   static_cast<FeatureAccumT>(kSampleWeight)));
            }
        }
    }
}

// -------------------------------------------------------------------------
// M3: blend kernel.
//
// The outputs hold the carried-forward base values and the accumulators
// hold this call's sums of (tsdf * weight), weight and (feature * weight).
// Where this call added weight, blend the two running averages:
//   x = (x_old * w_old + sum_w_x) / (w_old + sum_w).
// Voxels this call did not touch are left exactly as carried forward,
// including base voxels with zero weight but a non-zero stored value.
// -------------------------------------------------------------------------

// Integer features (uint8) are rounded to nearest and clamped to the
// dtype's range; a plain cast would truncate a quotient such as 36.999996
// down to 36.
template <typename FeatureDataType, typename FeatureAccumT>
__device__ inline FeatureDataType
featureFromAccum(const FeatureAccumT value) {
    static_assert(std::is_floating_point_v<FeatureAccumT>,
                  "feature accumulators are floating point");
    if constexpr (std::is_integral_v<FeatureDataType>) {
        const FeatureAccumT lo =
            static_cast<FeatureAccumT>(std::numeric_limits<FeatureDataType>::min());
        const FeatureAccumT hi =
            static_cast<FeatureAccumT>(std::numeric_limits<FeatureDataType>::max());
        const FeatureAccumT r = ::round(value);
        return static_cast<FeatureDataType>(r < lo ? lo : (r > hi ? hi : r));
    } else {
        return static_cast<FeatureDataType>(value);
    }
}

template <typename ScalarDataType,
          typename AccumT,
          typename FeatureDataType,
          typename FeatureAccumT>
__global__ void
blendAccumulatorsKernel(const int64_t totalVoxels,
                        const bool hasFeatures,
                        const int64_t featureDim,
                        const torch::PackedTensorAccessor64<AccumT, 1> sumTsdfAcc,
                        const torch::PackedTensorAccessor64<AccumT, 1> sumWeightsAcc,
                        const torch::PackedTensorAccessor64<FeatureAccumT, 2> sumFeaturesAcc,
                        torch::PackedTensorAccessor64<ScalarDataType, 1> outTsdfAcc,
                        torch::PackedTensorAccessor64<ScalarDataType, 1> outWeightsAcc,
                        torch::PackedTensorAccessor64<FeatureDataType, 2> outFeaturesAcc) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalVoxels) {
        return;
    }

    const AccumT sumW = sumWeightsAcc[idx];
    if (!(sumW > AccumT(0))) {
        return; // no sample this call: keep the carried-forward values
    }

    const AccumT oldW = static_cast<AccumT>(outWeightsAcc[idx]);
    const AccumT oldT = static_cast<AccumT>(outTsdfAcc[idx]);
    const AccumT w    = oldW + sumW;
    if (!(w > AccumT(0))) {
        // Only a negative input weight can cancel this call's samples; keep
        // the carried-forward values rather than divide by zero.
        return;
    }
    outTsdfAcc[idx] = static_cast<ScalarDataType>((oldT * oldW + sumTsdfAcc[idx]) / w);
    // A voxel crossed by many rays can exceed the sidecar dtype's range (65504
    // for fp16); saturate rather than store inf, which would turn the next
    // frame's tsdf * weight into NaN.
    const AccumT wMax  = static_cast<AccumT>(std::numeric_limits<ScalarDataType>::max());
    outWeightsAcc[idx] = static_cast<ScalarDataType>(w < wMax ? w : wMax);
    if (hasFeatures) {
        const FeatureAccumT oldWF = static_cast<FeatureAccumT>(oldW);
        const FeatureAccumT wF    = static_cast<FeatureAccumT>(w);
        for (int64_t d = 0; d < featureDim; ++d) {
            const FeatureAccumT oldF = static_cast<FeatureAccumT>(outFeaturesAcc[idx][d]);
            outFeaturesAcc[idx][d] =
                featureFromAccum<FeatureDataType>((oldF * oldWF + sumFeaturesAcc[idx][d]) / wF);
        }
    }
}

// -------------------------------------------------------------------------
// Host orchestrator.
//
// Given an already-merged union grid plus the new input (points +
// features), run the three-kernel pipeline above. Sequestered into a
// helper so the public entry points (single frame, with features, and
// the per-frame loop) share everything except input validation.
// -------------------------------------------------------------------------

#define DISPATCH_FEATURE_TYPE_LIDAR(SCALAR, FEAT_TYPE, ...)             \
    if (hasFeatures && (FEAT_TYPE) == torch::kUInt8) {                  \
        using feature_t = uint8_t;                                      \
        /* uint8 atomicAdd unsupported on-device; accumulate in fp32 */ \
        using feature_accum_t = float;                                  \
        __VA_ARGS__();                                                  \
    } else {                                                            \
        using feature_t       = SCALAR;                                 \
        using feature_accum_t = at::opmath_type<SCALAR>;                \
        __VA_ARGS__();                                                  \
    }

std::tuple<JaggedTensor, JaggedTensor, JaggedTensor>
doIntegrateFromPoints(const double truncationMargin,
                      const JaggedTensor &points,
                      const torch::Tensor &sensorOrigins,
                      const JaggedTensor &pointFeatures,
                      const GridBatchData &unionGrid,
                      const GridBatchData &baseGrid,
                      const JaggedTensor &tsdf,
                      const JaggedTensor &weights,
                      const JaggedTensor &features,
                      bool carveFreeSpace) {
    const c10::cuda::CUDAGuard device_guard(tsdf.device());

    const int64_t totalOutVoxels = unionGrid.totalVoxels();
    const int64_t featureDim     = features.rsize(-1);
    const bool hasFeatures       = featureDim > 0;

    torch::Tensor outTsdf    = torch::empty({totalOutVoxels}, tsdf.jdata().options());
    torch::Tensor outWeights = torch::empty({totalOutVoxels}, weights.jdata().options());
    // Always allocate with totalOutVoxels rows so the final
    // `unionGrid.jaggedTensor(outFeatures)` size-check passes
    // uniformly (featureDim=0 in the no-features case, matching the
    // depth integrator's convention in IntegrateTSDF.cu:841).
    torch::Tensor outFeatures =
        torch::empty({totalOutVoxels, featureDim}, features.jdata().options());

    // An empty union (no finite points on an empty grid) has nothing to
    // update, and a zero-block launch is invalid.
    if (totalOutVoxels == 0) {
        return {unionGrid.jaggedTensor(outTsdf),
                unionGrid.jaggedTensor(outWeights),
                unionGrid.jaggedTensor(outFeatures)};
    }

    AT_DISPATCH_V2(
        tsdf.scalar_type(),
        "integrateTSDFFromPointsKernel",
        AT_WRAP([&] {
            DISPATCH_FEATURE_TYPE_LIDAR(scalar_t, features.scalar_type(), [&] {
                // Accumulators for this call's samples only, zero-initialised,
                // in the op-math type (float for fp16, double for fp64). They
                // never alias the outputs, which hold the carried-forward
                // base values until the blend pass.
                using accum_t = at::opmath_type<scalar_t>;
                const auto accumOpts =
                    outTsdf.options().dtype(c10::CppTypeToScalarType<accum_t>::value);
                const torch::Tensor tsdfAccum    = torch::zeros({totalOutVoxels}, accumOpts);
                const torch::Tensor weightsAccum = torch::zeros({totalOutVoxels}, accumOpts);
                const auto featureAccumOpts =
                    outTsdf.options().dtype(c10::CppTypeToScalarType<feature_accum_t>::value);
                const torch::Tensor featuresAccum =
                    hasFeatures ? torch::zeros({totalOutVoxels, featureDim}, featureAccumOpts)
                                : torch::empty({0, 0}, featureAccumOpts);

                const auto stream = at::cuda::getCurrentCUDAStream();

                // Use the JaggedTensor-valued packed_accessor64 (not
                // jdata().packed_accessor64) so the kernel receives
                // JaggedRAcc64 with batch-aware `.batchIdx(i)` access.
                auto tsdfAcc = tsdf.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>();
                auto weightsAcc =
                    weights.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>();
                auto tsdfAccumAcc =
                    tsdfAccum.packed_accessor64<accum_t, 1, torch::RestrictPtrTraits>();
                auto weightsAccumAcc =
                    weightsAccum.packed_accessor64<accum_t, 1, torch::RestrictPtrTraits>();
                auto featuresAccumAcc =
                    featuresAccum.packed_accessor64<feature_accum_t, 2, torch::RestrictPtrTraits>();

                // Base-grid features as a 2-D jagged accessor in their own
                // dtype. In the no-features case we construct a sentinel JT
                // over an empty tensor (jidx empty, jlidx empty) so
                // JaggedTensor::from_data_indices_and_list_ids' size check
                // doesn't mis-trigger against the tsdf JT's
                // `size(0) = totalVoxels` indices tensor. The kernels guard
                // with `if (hasFeatures)` before dereferencing the accessor,
                // so the contents are never read.
                JaggedTensor baseFeaturesJagged;
                if (hasFeatures) {
                    baseFeaturesJagged = JaggedTensor::from_data_indices_and_list_ids(
                        features.jdata().reshape({features.jdata().size(0), featureDim}),
                        features.jidx(),
                        features.jlidx(),
                        features.num_outer_lists());
                } else {
                    auto idxOpts =
                        torch::TensorOptions().dtype(fvdb::JIdxScalarType).device(outTsdf.device());
                    baseFeaturesJagged = JaggedTensor::from_data_indices_and_list_ids(
                        torch::empty({0, 0}, outFeatures.options()),
                        torch::empty({0}, idxOpts),
                        torch::empty({0, 1}, idxOpts),
                        /*num_tensors=*/1);
                }
                auto baseFeaturesAcc =
                    baseFeaturesJagged.packed_accessor64<feature_t, 2, torch::RestrictPtrTraits>();

                // Step 1: carry the base grid's values forward onto the union grid.
                {
                    const uint64_t problemSize = unionGrid.totalLeaves() * VOXELS_PER_LEAF;
                    const int64_t blocks       = GET_BLOCKS(problemSize, DEFAULT_BLOCK_DIM);
                    carryForwardBaseGridKernel<scalar_t, feature_t>
                        <<<blocks, DEFAULT_BLOCK_DIM, 0, stream.stream()>>>(
                            baseGrid.deviceAccessor(),
                            unionGrid.deviceAccessor(),
                            hasFeatures,
                            featureDim,
                            tsdfAcc,
                            weightsAcc,
                            baseFeaturesAcc,
                            outTsdf.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                            outWeights.packed_accessor64<scalar_t, 1, torch::RestrictPtrTraits>(),
                            outFeatures
                                .packed_accessor64<feature_t, 2, torch::RestrictPtrTraits>());
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                }

                // Step 2: ray-walk every point and accumulate. Points and
                // origins are read in the op-math type, whichever of fp16,
                // fp32 or fp64 the caller passed: fp16 sidecars can take fp32 world
                // coordinates, which keep LiDAR-range endpoints off fp16's
                // coarse lattice (1.6 cm spacing at 16-32 m).
                const auto mathDtype         = c10::CppTypeToScalarType<accum_t>::value;
                const JaggedTensor pointsM   = points.scalar_type() == mathDtype
                                                   ? points
                                                   : points.jagged_like(points.jdata().to(mathDtype));
                const torch::Tensor originsM = sensorOrigins.to(mathDtype);
                auto pointsAcc = pointsM.packed_accessor64<accum_t, 2, torch::RestrictPtrTraits>();
                auto sensorAcc = originsM.packed_accessor64<accum_t, 2, torch::RestrictPtrTraits>();
                auto pointFeaturesAcc =
                    pointFeatures.packed_accessor64<feature_t, 2, torch::RestrictPtrTraits>();
                const int64_t totalPoints = points.jdata().size(0);
                if (totalPoints > 0) {
                    const int64_t blocks = GET_BLOCKS(totalPoints, DEFAULT_BLOCK_DIM);
                    rayWalkIntegrateKernel<scalar_t, accum_t, feature_t, feature_accum_t>
                        <<<blocks, DEFAULT_BLOCK_DIM, 0, stream.stream()>>>(
                            unionGrid.deviceAccessor(),
                            pointsAcc,
                            sensorAcc,
                            hasFeatures,
                            featureDim,
                            pointFeaturesAcc,
                            truncationMargin,
                            carveFreeSpace,
                            tsdfAccumAcc,
                            weightsAccumAcc,
                            featuresAccumAcc);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                }

                // Step 3: blend this call's sums into the carried-forward values.
                {
                    const int64_t blocks = GET_BLOCKS(totalOutVoxels, DEFAULT_BLOCK_DIM);
                    blendAccumulatorsKernel<scalar_t, accum_t, feature_t, feature_accum_t>
                        <<<blocks, DEFAULT_BLOCK_DIM, 0, stream.stream()>>>(
                            totalOutVoxels,
                            hasFeatures,
                            featureDim,
                            tsdfAccum.packed_accessor64<accum_t, 1>(),
                            weightsAccum.packed_accessor64<accum_t, 1>(),
                            featuresAccum.packed_accessor64<feature_accum_t, 2>(),
                            outTsdf.packed_accessor64<scalar_t, 1>(),
                            outWeights.packed_accessor64<scalar_t, 1>(),
                            outFeatures.packed_accessor64<feature_t, 2>());
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                }
            });
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);

    // outFeatures is `{totalOutVoxels, 0}` in the no-features case,
    // which passes `GridBatchData::jaggedTensor`'s size check
    // uniformly (matches the depth integrator's pattern -- see
    // IntegrateTSDF.cu:866).
    return {unionGrid.jaggedTensor(outTsdf),
            unionGrid.jaggedTensor(outWeights),
            unionGrid.jaggedTensor(outFeatures)};
}

// Build the union of the base grid and the new-point truncation shell;
// reused by both public entry points.
c10::intrusive_ptr<GridBatchData>
buildUnionGrid(const c10::intrusive_ptr<GridBatchData> &baseGrid,
               const JaggedTensor &points,
               double truncationMargin) {
    auto pointShell = buildPointTruncationShell(points, *baseGrid, truncationMargin);
    return mergeGrids(*baseGrid, *pointShell);
}

// Point and origin dtypes the truncation-shell builder and the kernels
// handle; they need not match the sidecar dtype.
bool
isPointDtype(const c10::ScalarType dtype) {
    return dtype == torch::kHalf || dtype == torch::kFloat || dtype == torch::kDouble;
}

// Common input validation for both public entry points.
void
checkCommonInputs(const c10::intrusive_ptr<GridBatchData> &grid,
                  const JaggedTensor &points,
                  const torch::Tensor &sensorOrigins,
                  const JaggedTensor &tsdf,
                  const JaggedTensor &weights) {
    TORCH_CHECK_VALUE(grid != nullptr, "grid must be non-null");
    TORCH_CHECK_VALUE(grid->device().is_cuda(), "integrateTSDFFromPoints requires a CUDA grid");
    for (const auto &[name, device]: {std::pair{"points", points.device()},
                                      std::pair{"sensorOrigins", sensorOrigins.device()},
                                      std::pair{"tsdf", tsdf.device()},
                                      std::pair{"weights", weights.device()}}) {
        TORCH_CHECK_VALUE(device == grid->device(),
                          name,
                          " must be on the grid's device (",
                          grid->device(),
                          "); got ",
                          device);
    }
    TORCH_CHECK_VALUE(points.rdim() == 2 && points.rsize(-1) == 3,
                      "points must have shape [B, N, 3]");
    TORCH_CHECK_VALUE(sensorOrigins.dim() == 2 && sensorOrigins.size(1) == 3,
                      "sensorOrigins must have shape [B, 3]");
    TORCH_CHECK_VALUE(sensorOrigins.size(0) == grid->batchSize(),
                      "sensorOrigins batch size (",
                      sensorOrigins.size(0),
                      ") must match grid batch size (",
                      grid->batchSize(),
                      ")");
    TORCH_CHECK_VALUE(points.num_outer_lists() == grid->batchSize(),
                      "points batch size (",
                      points.num_outer_lists(),
                      ") must match grid batch size (",
                      grid->batchSize(),
                      ")");
    TORCH_CHECK_VALUE(tsdf.num_outer_lists() == grid->batchSize(),
                      "tsdf batch size (",
                      tsdf.num_outer_lists(),
                      ") must match grid batch size (",
                      grid->batchSize(),
                      ")");
    TORCH_CHECK_VALUE(weights.num_outer_lists() == grid->batchSize(),
                      "weights batch size must match grid batch size");
    TORCH_CHECK_TYPE(tsdf.is_floating_point(), "tsdf must be a floating-point dtype");
    TORCH_CHECK_TYPE(weights.scalar_type() == tsdf.scalar_type(),
                     "weights dtype must match tsdf dtype");
    // Points and origins may be fp16, fp32 or fp64, independent of the
    // sidecar dtype (e.g. fp32 coordinates with fp16 sidecars); the kernel
    // reads them in the sidecar's op-math type.
    TORCH_CHECK_TYPE(isPointDtype(points.scalar_type()),
                     "points must be float16, float32 or float64; got ",
                     points.scalar_type());
    TORCH_CHECK_TYPE(isPointDtype(sensorOrigins.scalar_type()),
                     "sensorOrigins must be float16, float32 or float64; got ",
                     sensorOrigins.scalar_type());
    TORCH_CHECK_VALUE(tsdf.numel() == grid->totalVoxels(),
                      "tsdf size (",
                      tsdf.numel(),
                      ") must equal grid totalVoxels (",
                      grid->totalVoxels(),
                      ")");
    TORCH_CHECK_VALUE(weights.numel() == grid->totalVoxels(), "weights size mismatch");
}

} // anonymous namespace

// -------------------------------------------------------------------------
// Public entry points.
// -------------------------------------------------------------------------

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor>
integrateTSDFFromPoints(const c10::intrusive_ptr<GridBatchData> grid,
                        const double truncationMargin,
                        const JaggedTensor &points,
                        const torch::Tensor &sensorOrigins,
                        const JaggedTensor &tsdf,
                        const JaggedTensor &weights,
                        bool carveFreeSpace) {
    checkCommonInputs(grid, points, sensorOrigins, tsdf, weights);

    auto unionGrid = buildUnionGrid(grid, points, truncationMargin);

    // Empty JaggedTensor placeholders for the features / pointFeatures
    // slots. `doIntegrateFromPoints` decides `hasFeatures` from the
    // `features.rsize(-1)` inner dimension -- a `[0, 0]` JT reports
    // `rsize(-1) == 0`, so this matches the no-features branch
    // cleanly. Convention matches the depth integrator in
    // IntegrateTSDF.cu:841 (`torch::empty({0, 0}, opts)`).
    const fvdb::JaggedTensor emptyFeatures      = torch::empty({0, 0}, tsdf.jdata().options());
    const fvdb::JaggedTensor emptyPointFeatures = torch::empty({0, 0}, tsdf.jdata().options());

    auto [newTsdf, newWeights, _unusedFeatures] = doIntegrateFromPoints(truncationMargin,
                                                                        points,
                                                                        sensorOrigins,
                                                                        emptyPointFeatures,
                                                                        *unionGrid,
                                                                        *grid,
                                                                        tsdf,
                                                                        weights,
                                                                        emptyFeatures,
                                                                        carveFreeSpace);

    return {unionGrid, newTsdf, newWeights};
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor, JaggedTensor>
integrateTSDFFromPointsWithFeatures(const c10::intrusive_ptr<GridBatchData> grid,
                                    const double truncationMargin,
                                    const JaggedTensor &points,
                                    const torch::Tensor &sensorOrigins,
                                    const JaggedTensor &tsdf,
                                    const JaggedTensor &features,
                                    const JaggedTensor &weights,
                                    const JaggedTensor &pointFeatures,
                                    bool carveFreeSpace) {
    checkCommonInputs(grid, points, sensorOrigins, tsdf, weights);

    TORCH_CHECK_VALUE(features.device() == grid->device() &&
                          pointFeatures.device() == grid->device(),
                      "features and pointFeatures must be on the grid's device (",
                      grid->device(),
                      ")");
    TORCH_CHECK_VALUE(features.rdim() == 2, "features must be 2-D [totalVoxels, featureDim]");
    TORCH_CHECK_VALUE(pointFeatures.rdim() == 2,
                      "pointFeatures must be 2-D [totalPoints, featureDim]");
    TORCH_CHECK_VALUE(features.rsize(-1) == pointFeatures.rsize(-1),
                      "features and pointFeatures must have the same featureDim");
    TORCH_CHECK_VALUE(features.numel() == grid->totalVoxels() * features.rsize(-1),
                      "features must have totalVoxels rows");
    TORCH_CHECK_VALUE(pointFeatures.num_outer_lists() == grid->batchSize(),
                      "pointFeatures batch size must match grid batch size");
    TORCH_CHECK_VALUE(pointFeatures.numel() == points.numel() / 3 * pointFeatures.rsize(-1),
                      "pointFeatures must have exactly one row per input point");
    // The kernel reads pointFeatures by the points' flat index, so each
    // batch item's rows must line up with its points, not just the total.
    TORCH_CHECK_VALUE(torch::equal(pointFeatures.joffsets(), points.joffsets()),
                      "pointFeatures must have the same per-grid point counts as points");
    // Matching dtype rules from the depth integrator: features must be
    // either the same fp dtype as tsdf, or uint8.
    TORCH_CHECK_TYPE(features.scalar_type() == tsdf.scalar_type() ||
                         features.scalar_type() == torch::kUInt8,
                     "features dtype must match tsdf dtype or be uint8");
    TORCH_CHECK_TYPE(pointFeatures.scalar_type() == features.scalar_type(),
                     "pointFeatures dtype must match features dtype");

    auto unionGrid = buildUnionGrid(grid, points, truncationMargin);

    auto [newTsdf, newWeights, newFeatures] = doIntegrateFromPoints(truncationMargin,
                                                                    points,
                                                                    sensorOrigins,
                                                                    pointFeatures,
                                                                    *unionGrid,
                                                                    *grid,
                                                                    tsdf,
                                                                    weights,
                                                                    features,
                                                                    carveFreeSpace);

    return {unionGrid, newTsdf, newWeights, newFeatures};
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, JaggedTensor>
integrateTSDFFromPointsFrames(const c10::intrusive_ptr<GridBatchData> grid,
                              const double truncationMargin,
                              const std::vector<torch::Tensor> &pointsPerFrame,
                              const torch::Tensor &sensorOrigins,
                              const JaggedTensor &tsdf,
                              const JaggedTensor &weights,
                              bool carveFreeSpace) {
    const int64_t N = static_cast<int64_t>(pointsPerFrame.size());
    TORCH_CHECK_VALUE(N > 0, "pointsPerFrame must have at least one frame");
    TORCH_CHECK_VALUE(sensorOrigins.dim() == 2 && sensorOrigins.size(0) == N &&
                          sensorOrigins.size(1) == 3,
                      "sensorOrigins must have shape [N=",
                      N,
                      ", 3]; got ",
                      sensorOrigins.sizes());
    TORCH_CHECK_VALUE(grid->batchSize() == 1,
                      "integrateTSDFFromPointsFrames currently supports "
                      "single-scene grids (batchSize = 1); got batchSize = ",
                      grid->batchSize());
    TORCH_CHECK_VALUE(grid->device().is_cuda(),
                      "integrateTSDFFromPointsFrames requires a CUDA grid");
    checkCommonInputs(
        grid, JaggedTensor(pointsPerFrame[0]), sensorOrigins.narrow(0, 0, 1), tsdf, weights);

    const at::cuda::CUDAGuard device_guard(tsdf.device());

    // Running accumulator: grid topology + TSDF / weights sidecars.
    // Semantically identical to the pre-refactor Python-looped pattern
    // (`for i: g,t,w = g.integrate_tsdf_from_points(trunc, pts[i],
    //   origin[i], t, w, carve)`), but keeps everything in C++
    // so we don't pay the per-frame Python dispatch + JaggedTensor
    // rewrap cost.
    //
    // We deliberately do NOT thread this through `PersistentTSDFState`
    // because the LiDAR per-frame path (`doIntegrateFromPoints`)
    // already produces fresh output tensors each frame via its
    // carry-forward + ray-walk + blend pipeline -- the state-holder's
    // grow-on-touch fast path can't fire here (the ray-walk
    // accumulator tensors are throwaway per-frame temporaries, not
    // persistent sidecars). Wrapping in `PersistentTSDFState` would
    // add an extra level of ref-counting without saving any work.
    c10::intrusive_ptr<GridBatchData> accumGrid = grid;
    JaggedTensor accumTsdf                      = tsdf;
    JaggedTensor accumWeights                   = weights;

    // Per-frame loop: build shell, call single-frame
    // `integrateTSDFFromPoints` logic inline, swap in new state.
    for (int64_t i = 0; i < N; ++i) {
        const torch::Tensor &ptsTensor = pointsPerFrame[i];
        TORCH_CHECK_VALUE(ptsTensor.dim() == 2 && ptsTensor.size(1) == 3,
                          "pointsPerFrame[",
                          i,
                          "] must be [N_i, 3]; got ",
                          ptsTensor.sizes());
        TORCH_CHECK_VALUE(ptsTensor.device() == tsdf.device(),
                          "pointsPerFrame[",
                          i,
                          "] must be on the same device as tsdf");
        TORCH_CHECK_TYPE(isPointDtype(ptsTensor.scalar_type()),
                         "pointsPerFrame[",
                         i,
                         "] must be float16, float32 or float64; got ",
                         ptsTensor.scalar_type());

        // Wrap the [N_i, 3] tensor as a batch-1 JaggedTensor to reuse
        // the existing buildUnionGrid + doIntegrateFromPoints helpers
        // unchanged.
        JaggedTensor ptsJagged = JaggedTensor(std::vector<torch::Tensor>{ptsTensor});

        // Matching slice of sensor origins. Keep as [1, 3] because
        // the existing single-frame API expects `[batchSize, 3]`
        // with batchSize = grid.batchSize() = 1.
        torch::Tensor originI = sensorOrigins.narrow(0, i, 1).contiguous();

        // Step 1: union grid for THIS frame's shell + current accum.
        auto unionGrid = buildUnionGrid(accumGrid, ptsJagged, truncationMargin);

        // Step 2: doIntegrateFromPoints (carry-forward + ray-walk + blend).
        // No features in this API (colour-features come via the
        // `*WithFeatures` variant; if we add a batched +features
        // entry point later, it plumbs features the same way as the
        // single-frame one does).
        const fvdb::JaggedTensor emptyFeatures = torch::empty({0, 0}, accumTsdf.jdata().options());
        const fvdb::JaggedTensor emptyPointFeatures =
            torch::empty({0, 0}, accumTsdf.jdata().options());

        auto [newTsdf, newWeights, _unusedFeatures] = doIntegrateFromPoints(truncationMargin,
                                                                            ptsJagged,
                                                                            originI,
                                                                            emptyPointFeatures,
                                                                            *unionGrid,
                                                                            *accumGrid,
                                                                            accumTsdf,
                                                                            accumWeights,
                                                                            emptyFeatures,
                                                                            carveFreeSpace);

        // Swap state to the new union grid + freshly blended
        // sidecars. Old accumGrid / accumTsdf / accumWeights refs
        // drop out of scope here and any GPU memory they held is
        // reclaimed by the caching allocator on next allocation.
        accumGrid    = unionGrid;
        accumTsdf    = newTsdf;
        accumWeights = newWeights;
    }

    return {accumGrid, accumTsdf, accumWeights};
}

} // namespace fvdb::detail::ops
