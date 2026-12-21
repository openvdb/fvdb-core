// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include <fvdb/detail/ops/RayImplicitIntersection.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/ForEachCPU.h>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/cuda/Caching.cuh>
#include <fvdb/detail/utils/cuda/ForEachCUDA.cuh>

#include <ATen/OpMathType.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Half.h>

#include <cmath>
#include <tuple>
#include <type_traits>

namespace fvdb {
namespace detail {
namespace ops {
namespace {

constexpr int INVALID_SIGN = 10;

// Classify a voxel's SDF value as inside (-1), outside (+1), or "no reference" (INVALID_SIGN).
//
// Both NaN and *exactly* zero map to INVALID_SIGN, i.e. they are treated as gaps that neither seed
// the sign reference nor trigger a crossing. NaN is an explicit gap marker. Exact zero is the
// background/no-data fill of a sparse narrow band: `reinitialize_sdf` gives an exactly-0 input
// voxel a zero frozen sign and leaves it at 0 (e.g. the unobserved fill from integrate_tsdf), so a
// ray that starts far from the surface walks a long prefix of active-but-no-data 0 voxels before
// reaching real signed data. Mapping 0 to a real sign (the mathematical `sgn(0) == 0`) would let
// that background seed a bogus reference and report a spurious crossing the instant the ray touched
// the first genuine +/- voxel (issue #692). A true
// on-surface voxel is still bracketed by its signed neighbours, so this only costs bracket-entry
// (rather than interpolated) precision on the vanishingly rare exactly-0 sample.
template <typename T>
__forceinline__ __hostdev__ int
sgn(const T &val) {
    if (val != val || val == T(0)) {
        return INVALID_SIGN;
    }
    return (T(0) < val) - (val < T(0));
}

// Per-ray SDF zero-crossing search.
//
// Semantics match nanovdb::ZeroCrossing: the FIRST valid (signed, non-gap) voxel along the ray
// seeds the sign reference, and the first subsequent voxel with the opposite sign is reported as
// the hit. This naturally handles both rays that start outside the surface (first sample positive,
// hit on crossing into the negative band) AND rays that start inside the surface (first sample
// negative, hit on crossing back out into the positive band) without baking a fixed
// "positive = outside" convention into the kernel.
//
// A "gap" voxel is one whose value carries no sign: NaN, or *exactly* zero. Unlike a classic dense
// nanovdb level set (where inactive voxels carry the signed background value, so the sign field is
// defined everywhere along the ray), an fvdb OnIndexGrid carries no background sign in inactive
// voxels, and TSDF-derived grids additionally contain *active* voxels with value 0 -- the
// unobserved / out-of-band no-data fill left behind by integrate_tsdf + reinitialize_sdf. Seeding
// the reference from such a 0 would report a spurious crossing the instant the ray reached the
// first genuine +/- voxel (issue #692), so gaps neither seed the reference nor trigger a hit; the
// band-continuity check then falls back to bracket-entry time on the next valid voxel. See sgn().
//
// Performance notes:
//
//  - All output writes go through `_storeStreaming` / `_storeStreamingPair`, which use the
//    write-through cache hint (`__stwt`, PTX `st.global.wt`) for these write-once outputs.
//  - `gridScalars` is read through the read-only data cache via `_loadReadOnly` (`__ldg`, `.NC`
//    in SASS) so the side-buffer SDF data shares cache capacity instead of contending with the
//    leaf accessor.
//  - Time / scalar arithmetic is done in `MathType = at::opmath_type<ScalarT>` so `c10::Half`
//    rays get fp32-precision interpolation; we cast back to `ScalarT` only at the streaming-store
//    boundary (the autograd hit times stay in `MathType`).
//  - `EpsZero` is a compile-time flag dispatched from the launcher when `eps == 0`, eliding the
//    `if (deltaT < eps) continue;` branch which is the overwhelmingly common case.
//  - `WithHits` (the autograd path) also records, for a contiguous hit, the batch-wide indices and
//    times of the two bracketing voxels: the hit time is
//    lam * t_prev + (1 - lam) * t_cur with lam = s_cur / (s_cur - s_prev), so these are all the
//    backward needs. Other rays keep the -1 indices the launcher fills in (no gradient: a
//    non-contiguous hit snaps to bracket-entry time, which does not depend on the scalars).
template <typename ScalarT,
          bool EpsZero,
          bool WithHits,
          template <typename T, int32_t D>
          typename JaggedAccessor,
          template <typename T, int32_t D>
          typename TensorAccessor>
__hostdev__ inline void
rayImplicitCallback(int32_t bidx,
                    int32_t eidx,
                    JaggedAccessor<ScalarT, 2> raysO,
                    JaggedAccessor<ScalarT, 2> raysD,
                    JaggedAccessor<ScalarT, 1> gridScalarsJ,
                    BatchGridAccessor batchAcc,
                    TensorAccessor<ScalarT, 1> outTimes,
                    TensorAccessor<int64_t, 2> outHitIndices,
                    TensorAccessor<at::opmath_type<ScalarT>, 2> outHitTimes,
                    at::opmath_type<ScalarT> eps) {
    using MathType = at::opmath_type<ScalarT>;

    const nanovdb::OnIndexGrid *gpuGrid = batchAcc.grid(bidx);
    const auto gridAcc                  = gpuGrid->getAccessor();

    const VoxelCoordTransform transform = batchAcc.dualTransform(bidx);
    const nanovdb::CoordBBox dualBbox   = batchAcc.dualBbox(bidx);
    const int64_t voxelBase             = batchAcc.voxelOffset(bidx);

    const auto rayO  = raysO.data()[eidx];
    const auto rayD  = raysD.data()[eidx];
    auto gridScalars = gridScalarsJ.data();
    nanovdb::math::Ray<ScalarT> rayVox =
        transform.applyToRay(rayO[0], rayO[1], rayO[2], rayD[0], rayD[1], rayD[2]);
    if (!rayVox.clip(dualBbox)) {
        _storeStreaming(&outTimes[eidx], static_cast<ScalarT>(-1.0));
        return;
    }

    // Reference state is seeded from the FIRST valid (non-NaN) voxel along the ray (see kernel docs
    // above). `scalarSign == INVALID_SIGN` is the "no reference yet" sentinel; we only flag a hit
    // once it has been replaced by a real voxel sign and the next valid voxel disagrees with it.
    int scalarSign      = INVALID_SIGN;
    MathType lastScalar = MathType(0);
    MathType lastTime   = MathType(0);
    MathType lastT1     = MathType(0);
    int64_t lastIndex   = -1;
    bool found          = false;

    for (auto it = HDDALeafVoxelIterator<decltype(gridAcc), ScalarT>(rayVox, gridAcc); it.isValid();
         it++) {
        const MathType t0     = it->second.t0;
        const MathType t1     = it->second.t1;
        const MathType deltaT = t1 - t0;
        if constexpr (!EpsZero) {
            if (deltaT < eps) {
                continue;
            }
        }

        const nanovdb::Coord &ijk = it->first;
        // gridScalars is the whole batch's jdata: offset the grid-local index by the grid's base.
        const int64_t voxelIndex  = static_cast<int64_t>(gridAcc.getValue(ijk)) - 1 + voxelBase;
        const MathType voxelValue = static_cast<MathType>(_loadReadOnly(&gridScalars[voxelIndex]));
        const MathType voxelTime  = MathType(0.5) * (t0 + t1);
        const int voxelSign       = sgn(voxelValue);

        const bool isValid = (voxelSign != INVALID_SIGN);
        const bool hasRef  = (scalarSign != INVALID_SIGN);
        const bool isHit   = isValid && hasRef && (scalarSign != voxelSign);

        if (isHit) {
            // Sub-voxel-precise hit time when the previous sample is contiguous along the ray
            // (typical narrow-band traversal): linear-interpolate between the bracketing (time,
            // value) pairs. When there is a gap between the previous valid voxel and this one —
            // either inactive voxels in the iterator or a run of NaN tile values — fall back to
            // bracket-entry time to avoid interpolating across empty space.
            const bool contiguous   = (t0 == lastT1);
            const MathType lamCont  = voxelValue / (voxelValue - lastScalar);
            const MathType timeCont = lamCont * lastTime + (MathType(1) - lamCont) * voxelTime;
            const MathType hitTime  = contiguous ? timeCont : t0;
            _storeStreaming(&outTimes[eidx], static_cast<ScalarT>(hitTime));
            if constexpr (WithHits) {
                if (contiguous) {
                    _storeStreamingPair(&outHitIndices[eidx][0], lastIndex, voxelIndex);
                    _storeStreamingPair(&outHitTimes[eidx][0], lastTime, voxelTime);
                }
            }
            found = true;
            break;
        }

        // Only update the sign-reference state from valid (non-NaN) voxels; NaN voxels are treated
        // as gaps so a subsequent valid voxel will see `contiguous == false` and fall back to
        // bracket-entry time.
        if (isValid) {
            scalarSign = voxelSign;
            lastScalar = voxelValue;
            lastTime   = voxelTime;
            lastT1     = t1;
            lastIndex  = voxelIndex;
        }
    }
    if (!found) {
        _storeStreaming(&outTimes[eidx], static_cast<ScalarT>(-1.0));
    }
}

template <torch::DeviceType DeviceTag, typename scalar_t, bool EpsZero, bool WithHits>
    requires(std::is_same_v<scalar_t, float> || std::is_same_v<scalar_t, double> ||
             std::is_same_v<scalar_t, c10::Half>)
void
launchRayImplicit(const GridBatchData &batchHdl,
                  const JaggedTensor &rayO,
                  const JaggedTensor &rayD,
                  const JaggedTensor &gridScalars,
                  torch::Tensor &outTimes,
                  torch::Tensor &outHitIndices,
                  torch::Tensor &outHitTimes,
                  float eps) {
    using MathType      = at::opmath_type<scalar_t>;
    auto batchAcc       = gridBatchAccessor<DeviceTag>(batchHdl);
    auto rayDAcc        = jaggedAccessor<DeviceTag, scalar_t, 2>(rayD);
    auto gridScalarsAcc = jaggedAccessor<DeviceTag, scalar_t, 1>(gridScalars);
    auto outTimesAcc    = tensorAccessor<DeviceTag, scalar_t, 1>(outTimes);
    auto hitIndicesAcc  = tensorAccessor<DeviceTag, int64_t, 2>(outHitIndices);
    auto hitTimesAcc    = tensorAccessor<DeviceTag, MathType, 2>(outHitTimes);
    const MathType epsT = MathType(eps); // not rounded to half for half rays

    if constexpr (DeviceTag == torch::kCUDA) {
        auto cb = [=]
            __device__(int32_t bidx, int32_t eidx, int32_t, JaggedRAcc64<scalar_t, 2> rOA) {
                rayImplicitCallback<scalar_t, EpsZero, WithHits, JaggedRAcc64, TorchRAcc64>(
                    bidx,
                    eidx,
                    rOA,
                    rayDAcc,
                    gridScalarsAcc,
                    batchAcc,
                    outTimesAcc,
                    hitIndicesAcc,
                    hitTimesAcc,
                    epsT);
            };
        forEachJaggedElementChannelCUDA<scalar_t, 2>(1, rayO, cb);
    } else {
        auto cb = [=](int32_t bidx, int32_t eidx, int32_t, JaggedAcc<scalar_t, 2> rOA) {
            rayImplicitCallback<scalar_t, EpsZero, WithHits, JaggedAcc, TorchAcc>(bidx,
                                                                                  eidx,
                                                                                  rOA,
                                                                                  rayDAcc,
                                                                                  gridScalarsAcc,
                                                                                  batchAcc,
                                                                                  outTimesAcc,
                                                                                  hitIndicesAcc,
                                                                                  hitTimesAcc,
                                                                                  epsT);
        };
        forEachJaggedElementChannelCPU<scalar_t, 2>(1, rayO, cb);
    }
}

template <torch::DeviceType DeviceTag>
std::tuple<JaggedTensor, torch::Tensor, torch::Tensor>
RayImplicitIntersection(const GridBatchData &batchHdl,
                        const JaggedTensor &rayO,
                        const JaggedTensor &rayD,
                        const JaggedTensor &gridScalars,
                        float eps,
                        bool withHits) {
    batchHdl.checkDevice(rayO);
    batchHdl.checkDevice(rayD);
    batchHdl.checkDevice(gridScalars);
    TORCH_CHECK_VALUE(std::isfinite(eps) && eps >= 0.0f, "eps must be finite and non-negative");
    TORCH_CHECK_VALUE(batchHdl.batchSize() == rayO.num_outer_lists(),
                      "ray_origins must have the same batch size as the grid batch");
    TORCH_CHECK_VALUE(batchHdl.batchSize() == rayD.num_outer_lists(),
                      "ray_directions must have the same batch size as the grid batch");
    TORCH_CHECK_TYPE(rayO.is_floating_point(), "ray_origins must have a floating point type");
    TORCH_CHECK_TYPE(rayD.is_floating_point(), "ray_directions must have a floating point type");
    TORCH_CHECK_TYPE(gridScalars.is_floating_point(),
                     "gridScalars must have a floating point type");

    TORCH_CHECK_TYPE(rayO.dtype() == rayD.dtype(), "all tensors must have the same type");
    TORCH_CHECK_TYPE(rayD.dtype() == gridScalars.dtype(), "all tensors must have the same type");

    TORCH_CHECK(rayO.rdim() == 2,
                std::string("Expected ray_origins to have 2 dimensions (shape (n, 3)) but got ") +
                    std::to_string(rayO.rdim()) + " dimensions");
    TORCH_CHECK(
        rayD.rdim() == 2,
        std::string("Expected ray_directions to have 2 dimensions (shape (n, 3)) but got ") +
            std::to_string(rayD.rdim()) + " dimensions");

    TORCH_CHECK(rayD.rsize(0) == rayO.rsize(0),
                std::string("Expected ray_origins and ray_directions to have the same shape "));
    TORCH_CHECK(rayO.rsize(1) == 3, std::string("Expected ray_origins to have shape (n, 3)"));
    TORCH_CHECK(rayD.rsize(1) == 3, std::string("Expected ray_directions to have shape (n, 3)"));

    TORCH_CHECK(
        gridScalars.rdim() == 1,
        std::string("Expected grid_scalars to have 1 dimension (shape (num_voxels,)) but got ") +
            std::to_string(gridScalars.rdim()) + " dimensions");
    TORCH_CHECK(gridScalars.rsize(0) == batchHdl.totalVoxels(),
                std::string("ray_implicit_intersection iterates leaf voxels "
                            "(HDDALeafVoxelIterator) and needs exactly one scalar per active "
                            "voxel, but got ") +
                    std::to_string(gridScalars.rsize(0)) + " scalars for " +
                    std::to_string(batchHdl.totalVoxels()) +
                    " voxels. For per-active-value data that includes coarse tiles, iterate "
                    "with HDDAActiveValueIterator and branch on getDim().");

    auto optsF             = torch::TensorOptions().dtype(rayO.dtype()).device(rayO.device());
    torch::Tensor outTimes = torch::empty({rayO.rsize(0)}, optsF);
    // Hit voxels (autograd only): -1 unless the kernel records a contiguous hit.
    const int64_t numHitRows    = withHits ? rayO.rsize(0) : 0;
    torch::Tensor outHitIndices = torch::full({numHitRows, 2}, -1, optsF.dtype(torch::kInt64));
    torch::Tensor outHitTimes =
        torch::zeros({numHitRows, 2}, optsF.dtype(at::toOpMathType(rayO.scalar_type())));

    // `eps == 0` is the dominant call site (the Python binding's default). Specialise the kernel on
    // `EpsZero` so NVCC drops the per-voxel `deltaT < eps` branch and one register entirely in that
    // case.
    const bool epsZero = (eps == 0.0f);

    AT_DISPATCH_V2(
        rayO.scalar_type(),
        "RayImplicitIntersection",
        AT_WRAP([&]() {
            auto launch = [&](auto epsZeroTag, auto withHitsTag) {
                launchRayImplicit<DeviceTag,
                                  scalar_t,
                                  decltype(epsZeroTag)::value,
                                  decltype(withHitsTag)::value>(
                    batchHdl, rayO, rayD, gridScalars, outTimes, outHitIndices, outHitTimes, eps);
            };
            if (epsZero) {
                if (withHits) {
                    launch(std::true_type{}, std::true_type{});
                } else {
                    launch(std::true_type{}, std::false_type{});
                }
            } else {
                if (withHits) {
                    launch(std::false_type{}, std::true_type{});
                } else {
                    launch(std::false_type{}, std::false_type{});
                }
            }
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);

    return {rayO.jagged_like(outTimes), outHitIndices, outHitTimes};
}

void
checkListDims(const JaggedTensor &rayOrigins,
              const JaggedTensor &rayDirections,
              const JaggedTensor &gridScalars) {
    TORCH_CHECK_VALUE(
        rayOrigins.ldim() == 1,
        "Expected ray_origins to have 1 list dimension, i.e. be a single list of coordinate values, but got",
        rayOrigins.ldim(),
        "list dimensions");
    TORCH_CHECK_VALUE(
        rayDirections.ldim() == 1,
        "Expected ray_directions to have 1 list dimension, i.e. be a single list of coordinate values, but got",
        rayDirections.ldim(),
        "list dimensions");
    TORCH_CHECK_VALUE(
        gridScalars.ldim() == 1,
        "Expected grid_scalars to have 1 list dimension, i.e. be a single list of coordinate values, but got",
        gridScalars.ldim(),
        "list dimensions");
}

} // anonymous namespace

JaggedTensor
rayImplicitIntersection(const GridBatchData &batchHdl,
                        const JaggedTensor &rayOrigins,
                        const JaggedTensor &rayDirections,
                        const JaggedTensor &gridScalars,
                        float eps) {
    checkListDims(rayOrigins, rayDirections, gridScalars);
    return FVDB_DISPATCH_KERNEL_DEVICE(rayOrigins.device(), [&]() {
        return std::get<0>(RayImplicitIntersection<DeviceTag>(
            batchHdl, rayOrigins, rayDirections, gridScalars, eps, /*withHits=*/false));
    });
}

std::tuple<JaggedTensor, torch::Tensor, torch::Tensor>
rayImplicitIntersectionWithHits(const GridBatchData &batchHdl,
                                const JaggedTensor &rayOrigins,
                                const JaggedTensor &rayDirections,
                                const JaggedTensor &gridScalars,
                                float eps) {
    checkListDims(rayOrigins, rayDirections, gridScalars);
    return FVDB_DISPATCH_KERNEL_DEVICE(rayOrigins.device(), [&]() {
        return RayImplicitIntersection<DeviceTag>(
            batchHdl, rayOrigins, rayDirections, gridScalars, eps, /*withHits=*/true);
    });
}

} // namespace ops
} // namespace detail
} // namespace fvdb
