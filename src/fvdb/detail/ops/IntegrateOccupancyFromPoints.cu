// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
// IntegrateOccupancyFromPoints.cu
//
// Bayesian log-odds occupancy integrator for LiDAR / point-cloud
// sweeps. Sister primitive to `IntegrateTSDFFromPoints`: same shell
// allocator, same HDDA ray-walk; the only structural difference is
// the per-voxel update rule (log-odds increment instead of running
// weighted-average signed distance).
//
// Building blocks:
//   - `buildPointTruncationShell` for the new points' topology
//   - `mergeGrids` to keep the previous-frame topology
//   - `inject` to carry over previous log-odds values
//   - one CUDA kernel for the ray-walk log-odds update
//   - `torch.clamp` for the [log_odds_min, log_odds_max] cap
//
// Pipeline:
//   P0. Build topology: union of existing grid + truncation shell of
//       new points (identical to TSDF).
//   P1. Inject previous log-odds values into the new grid; new
//       voxels default to 0 (log-odds = 0 => p = 0.5 = unknown).
//   P2. Ray-walk kernel: one thread per input point. HDDA-walks
//       active voxels along the ray; for each voxel, classifies as
//       hit / miss / unknown and atomicAdd's the appropriate
//       log-odds delta.
//   P3. Clamp to [log_odds_min, log_odds_max].

#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>
#include <fvdb/VoxelCoordTransform.h>
#include <fvdb/detail/ops/BuildMergedGrids.h>
#include <fvdb/detail/ops/BuildPointTruncationShell.h>
#include <fvdb/detail/ops/Inject.h>
#include <fvdb/detail/ops/IntegrateOccupancyFromPoints.h>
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
#include <torch/types.h>

#include <cuda_runtime.h>

#include <cmath>
#include <utility>

namespace fvdb::detail::ops {

namespace {

using GridT = nanovdb::ValueOnIndex;

// -------------------------------------------------------------------------
// P2: ray-walk log-odds kernel.
//
// Mirrors `rayWalkIntegrateKernel` from IntegrateTSDFFromPoints.cu
// -- same HDDA-walk, same endpoint / free-band / unknown classification
// via the `sdfWorld` (range-to-surface) test -- but writes log-odds
// deltas instead of accumulating weighted signed-distance sums.
//
// Per-ray update rule:
//   - For each active voxel `v` along the ray within the walk window:
//       sdfWorld = ||P - O|| - ||v - O||
//       if sdfWorld > +truncationMargin (voxel on the sensor side of the endpoint, free):
//           log_odds[v] += logOddsMiss   (negative -> more likely free)
//       if sdfWorld in [-truncationMargin, +truncationMargin] (hit band):
//           log_odds[v] += logOddsHit    (positive -> more likely occupied)
//       else: unknown region behind the endpoint, skip.
//
// We DO NOT clamp in the kernel; the host-side `torch::clamp_` in the
// orchestrator does the bounded update in one shot after all rays
// have been integrated. This matches the additive-log-odds Bayesian
// semantics and avoids per-write atomicMin/Max complexity.
// -------------------------------------------------------------------------

// MathT is the op-math type of the log-odds dtype: points, origins and the
// log-odds accumulator are all read and written in it.
template <typename MathT>
__global__ void
rayWalkLogOddsKernel(const fvdb::BatchGridAccessor unionGridAcc,
                     const fvdb::JaggedRAcc64<MathT, 2> pointsAcc,
                     const fvdb::TorchRAcc64<MathT, 2> sensorOriginsAcc,
                     const double truncationMargin,
                     const double logOddsHit,
                     const double logOddsMiss,
                     fvdb::TorchRAcc64<MathT, 1> logOddsAccumAcc) {
    using Vec3T = nanovdb::math::Vec3<MathT>;
    using RayT  = nanovdb::math::Ray<MathT>;

    const int64_t totalPoints = pointsAcc.elementCount();
    const int64_t pointIdx    = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= totalPoints)
        return;

    const fvdb::JIdxType batchIdx = pointsAcc.batchIdx(pointIdx);

    const Vec3T originWorld(sensorOriginsAcc[batchIdx][0],
                            sensorOriginsAcc[batchIdx][1],
                            sensorOriginsAcc[batchIdx][2]);
    const Vec3T endpointWorld(pointsAcc.data()[pointIdx][0],
                              pointsAcc.data()[pointIdx][1],
                              pointsAcc.data()[pointIdx][2]);
    Vec3T dirWorld         = endpointWorld - originWorld;
    const MathT rangeWorld = dirWorld.length();
    if (!isfinite(rangeWorld) || rangeWorld < MathT(1e-8))
        return; // non-finite point or degenerate zero-length ray
    dirWorld = dirWorld / rangeWorld;

    // Walk from the sensor origin through the hit band. We always
    // carve free space here -- occupancy without free-space carving
    // degenerates to a "hit-set" tracker, which isn't what the
    // log-odds formulation needs.
    const MathT tWalkStart = MathT(0);
    const MathT tWalkEnd   = rangeWorld + MathT(truncationMargin);
    if (tWalkEnd <= tWalkStart)
        return;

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

    fvdb::HDDALeafVoxelIterator<decltype(acc), MathT> it(rayVox, acc);
    while (it.isValid()) {
        const nanovdb::Coord voxIjk = it->first;
        ++it;

        // World-space "signed distance along ray to endpoint":
        // positive = voxel is on the sensor side of the endpoint
        // (free space); negative = voxel is beyond the endpoint
        // (unknown region behind the observed surface).
        const Vec3T voxPosWorld = transform.applyInv<MathT>(static_cast<MathT>(voxIjk[0]),
                                                            static_cast<MathT>(voxIjk[1]),
                                                            static_cast<MathT>(voxIjk[2]));
        const Vec3T toVox       = voxPosWorld - originWorld;
        const MathT rangeToVox  = toVox.length();
        const MathT sdfWorld    = rangeWorld - rangeToVox;

        // Classify + pick log-odds delta.
        MathT logOddsDelta;
        if (sdfWorld > MathT(truncationMargin)) {
            // Free space (voxel is farther from the endpoint than the
            // truncation band; sensor side).
            logOddsDelta = static_cast<MathT>(logOddsMiss);
        } else if (sdfWorld >= -MathT(truncationMargin)) {
            // Hit band: within +/- truncationMargin of the endpoint.
            logOddsDelta = static_cast<MathT>(logOddsHit);
        } else {
            // Behind the endpoint -- unknown state, skip.
            continue;
        }

        const int64_t writeOffset =
            voxelOffsetBase + static_cast<int64_t>(acc.getValue(voxIjk)) - 1;
        atomAdd(&logOddsAccumAcc[writeOffset], logOddsDelta);
    }
}

// -------------------------------------------------------------------------
// Host orchestrator. Callable from both single-frame and batched paths.
// -------------------------------------------------------------------------

JaggedTensor
doIntegrateOccupancyFromPoints(const double truncationMargin,
                               const JaggedTensor &points,
                               const torch::Tensor &sensorOrigins,
                               const GridBatchData &unionGrid,
                               const GridBatchData &baseGrid,
                               const JaggedTensor &logOddsIn,
                               const double logOddsHit,
                               const double logOddsMiss,
                               const double logOddsMin,
                               const double logOddsMax) {
    const c10::cuda::CUDAGuard device_guard(logOddsIn.device());

    const int64_t totalOutVoxels = unionGrid.totalVoxels();

    // P1: allocate new log-odds tensor + inject previous values onto
    // the merged grid. New voxels default to zero (log-odds = 0 =>
    // p = 0.5 = unknown), which is the standard Bayesian prior for
    // an unobserved cell.
    torch::Tensor outLogOdds = torch::zeros({totalOutVoxels}, logOddsIn.jdata().options());
    if (totalOutVoxels == 0) {
        return unionGrid.jaggedTensor(outLogOdds);
    }
    {
        JaggedTensor dstJt = unionGrid.jaggedTensor(outLogOdds);
        // inject(dstGrid, srcGrid, dst, src): copies ijk-overlapping
        // voxels from src into dst; leaves non-overlapping slots
        // untouched (i.e. at the zero-init value). This is the same
        // state-carry-over pattern PersistentTSDFState uses.
        ops::inject(unionGrid, baseGrid, dstJt, logOddsIn);
        outLogOdds = dstJt.jdata();
    }

    // P2: ray-walk kernel, accumulating in the op-math type so many rays per
    // voxel don't lose precision in fp16. P3: clamp. The clamp is applied
    // after all rays have accumulated, so the Bayesian log-odds sum is
    // respected even if individual contributions overshoot the bounds.
    AT_DISPATCH_V2(
        logOddsIn.scalar_type(),
        "integrateOccupancyFromPointsKernel",
        AT_WRAP([&] {
            using accum_t              = at::opmath_type<scalar_t>;
            torch::Tensor logOddsAccum = outLogOdds.to(c10::CppTypeToScalarType<accum_t>::value);
            const auto stream          = at::cuda::getCurrentCUDAStream();
            // Points and origins are read in the op-math type, whichever of
            // fp16, fp32 or fp64 the caller passed, so fp16 log-odds can take
            // fp32 coordinates.
            const auto mathDtype         = c10::CppTypeToScalarType<accum_t>::value;
            const JaggedTensor pointsM   = points.scalar_type() == mathDtype
                                               ? points
                                               : points.jagged_like(points.jdata().to(mathDtype));
            const torch::Tensor originsM = sensorOrigins.to(mathDtype);
            auto pointsAcc = pointsM.packed_accessor64<accum_t, 2, torch::RestrictPtrTraits>();
            auto sensorAcc = originsM.packed_accessor64<accum_t, 2, torch::RestrictPtrTraits>();
            const int64_t totalPoints = points.jdata().size(0);
            if (totalPoints > 0) {
                const int64_t blocks = GET_BLOCKS(totalPoints, DEFAULT_BLOCK_DIM);
                rayWalkLogOddsKernel<accum_t><<<blocks, DEFAULT_BLOCK_DIM, 0, stream.stream()>>>(
                    unionGrid.deviceAccessor(),
                    pointsAcc,
                    sensorAcc,
                    truncationMargin,
                    logOddsHit,
                    logOddsMiss,
                    logOddsAccum.packed_accessor64<accum_t, 1, torch::RestrictPtrTraits>());
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            logOddsAccum.clamp_(logOddsMin, logOddsMax);
            outLogOdds = logOddsAccum.to(outLogOdds.scalar_type());
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);

    return unionGrid.jaggedTensor(outLogOdds);
}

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

void
checkCommonInputs(const c10::intrusive_ptr<GridBatchData> &grid,
                  const JaggedTensor &points,
                  const torch::Tensor &sensorOrigins,
                  const JaggedTensor &logOdds,
                  double logOddsMin,
                  double logOddsMax) {
    TORCH_CHECK_VALUE(grid != nullptr, "grid must be non-null");
    TORCH_CHECK_VALUE(grid->device().is_cuda(),
                      "integrateOccupancyFromPoints requires a CUDA grid");
    for (const auto &[name, device]: {std::pair{"points", points.device()},
                                      std::pair{"sensorOrigins", sensorOrigins.device()},
                                      std::pair{"logOdds", logOdds.device()}}) {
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
    TORCH_CHECK_VALUE(points.num_outer_lists() == grid->batchSize(), "points batch size mismatch");
    TORCH_CHECK_VALUE(logOdds.num_outer_lists() == grid->batchSize(),
                      "logOdds batch size mismatch");
    TORCH_CHECK_TYPE(logOdds.is_floating_point(), "logOdds must be a floating-point dtype");
    // Points and origins may be fp16, fp32 or fp64, independent of the
    // logOdds dtype; the kernel reads them in logOdds' op-math type.
    TORCH_CHECK_TYPE(isPointDtype(points.scalar_type()),
                     "points must be float16, float32 or float64; got ",
                     points.scalar_type());
    TORCH_CHECK_TYPE(isPointDtype(sensorOrigins.scalar_type()),
                     "sensorOrigins must be float16, float32 or float64; got ",
                     sensorOrigins.scalar_type());
    TORCH_CHECK_VALUE(logOdds.rdim() == 1,
                      "logOdds must be 1-D [totalVoxels]; got ",
                      logOdds.rdim(),
                      " dimensions");
    TORCH_CHECK_VALUE(logOdds.numel() == grid->totalVoxels(),
                      "logOdds size (",
                      logOdds.numel(),
                      ") must equal grid totalVoxels (",
                      grid->totalVoxels(),
                      ")");
    TORCH_CHECK_VALUE(logOddsMax > logOddsMin,
                      "logOddsMax (",
                      logOddsMax,
                      ") must be strictly greater than logOddsMin (",
                      logOddsMin,
                      ")");
}

} // anonymous namespace

// -------------------------------------------------------------------------
// Public entry points.
// -------------------------------------------------------------------------

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor>
integrateOccupancyFromPoints(const c10::intrusive_ptr<GridBatchData> grid,
                             const double truncationMargin,
                             const JaggedTensor &points,
                             const torch::Tensor &sensorOrigins,
                             const JaggedTensor &logOdds,
                             const double logOddsHit,
                             const double logOddsMiss,
                             const double logOddsMin,
                             const double logOddsMax) {
    checkCommonInputs(grid, points, sensorOrigins, logOdds, logOddsMin, logOddsMax);

    // Empty point cloud: nothing to integrate, so return the grid and
    // log-odds unchanged without building a union grid. This is a
    // shortcut, not a guard: `buildPointTruncationShell` handles empty
    // input, and the multi-frame path relies on that.
    if (points.numel() == 0) {
        return {grid, logOdds};
    }

    auto unionGrid  = buildUnionGrid(grid, points, truncationMargin);
    auto newLogOdds = doIntegrateOccupancyFromPoints(truncationMargin,
                                                     points,
                                                     sensorOrigins,
                                                     *unionGrid,
                                                     *grid,
                                                     logOdds,
                                                     logOddsHit,
                                                     logOddsMiss,
                                                     logOddsMin,
                                                     logOddsMax);
    return {unionGrid, newLogOdds};
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor>
integrateOccupancyFromPointsFrames(const c10::intrusive_ptr<GridBatchData> grid,
                                   const double truncationMargin,
                                   const std::vector<torch::Tensor> &pointsPerFrame,
                                   const torch::Tensor &sensorOrigins,
                                   const JaggedTensor &logOdds,
                                   const double logOddsHit,
                                   const double logOddsMiss,
                                   const double logOddsMin,
                                   const double logOddsMax) {
    const int64_t N = static_cast<int64_t>(pointsPerFrame.size());
    TORCH_CHECK_VALUE(N > 0, "pointsPerFrame must have at least one frame");
    TORCH_CHECK_VALUE(sensorOrigins.dim() == 2 && sensorOrigins.size(0) == N &&
                          sensorOrigins.size(1) == 3,
                      "sensorOrigins must have shape [N=",
                      N,
                      ", 3]; got ",
                      sensorOrigins.sizes());
    TORCH_CHECK_VALUE(grid->batchSize() == 1,
                      "integrateOccupancyFromPointsFrames supports "
                      "single-scene grids only (batchSize = 1); got ",
                      grid->batchSize());
    TORCH_CHECK_VALUE(grid->device().is_cuda(),
                      "integrateOccupancyFromPointsFrames requires a CUDA grid");
    checkCommonInputs(grid,
                      JaggedTensor(pointsPerFrame[0]),
                      sensorOrigins.narrow(0, 0, 1),
                      logOdds,
                      logOddsMin,
                      logOddsMax);

    const at::cuda::CUDAGuard device_guard(logOdds.device());

    // Running accumulator (same pattern as the LiDAR TSDF batched
    // path). Each frame builds a fresh shell, unions with accumGrid,
    // injects previous log-odds, ray-walks, and clamps. Old refs
    // drop out of scope each iteration; the caching allocator
    // reclaims memory.
    c10::intrusive_ptr<GridBatchData> accumGrid = grid;
    JaggedTensor accumLogOdds                   = logOdds;

    for (int64_t i = 0; i < N; ++i) {
        const torch::Tensor &ptsTensor = pointsPerFrame[i];
        TORCH_CHECK_VALUE(ptsTensor.dim() == 2 && ptsTensor.size(1) == 3,
                          "pointsPerFrame[",
                          i,
                          "] must be [N_i, 3]");
        TORCH_CHECK_VALUE(ptsTensor.device() == logOdds.device(),
                          "pointsPerFrame[",
                          i,
                          "] must be on the same device as logOdds");
        TORCH_CHECK_TYPE(isPointDtype(ptsTensor.scalar_type()),
                         "pointsPerFrame[",
                         i,
                         "] must be float16, float32 or float64; got ",
                         ptsTensor.scalar_type());

        JaggedTensor ptsJagged = JaggedTensor(std::vector<torch::Tensor>{ptsTensor});
        torch::Tensor originI  = sensorOrigins.narrow(0, i, 1).contiguous();

        auto unionGrid  = buildUnionGrid(accumGrid, ptsJagged, truncationMargin);
        auto newLogOdds = doIntegrateOccupancyFromPoints(truncationMargin,
                                                         ptsJagged,
                                                         originI,
                                                         *unionGrid,
                                                         *accumGrid,
                                                         accumLogOdds,
                                                         logOddsHit,
                                                         logOddsMiss,
                                                         logOddsMin,
                                                         logOddsMax);

        accumGrid    = unionGrid;
        accumLogOdds = newLogOdds;
    }

    return {accumGrid, accumLogOdds};
}

} // namespace fvdb::detail::ops
