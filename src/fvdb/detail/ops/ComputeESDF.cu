// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
// One-shot Euclidean Signed Distance Field (ESDF) computation over an
// integrated narrow-band TSDF.
//
// Composition pattern:
//
//    esdfGrid = dilateGrid(tsdfGrid, K = ceil(R / vs) + 1)     // topology
//    esdf     = torch.full(|esdfGrid|, +sentinel)              // sidecar
//    observedSign = torch.zeros(|esdfGrid|, int8)
//    esdfSeed(tsdfGrid, tsdf, weights, truncDist, esdfGrid, esdf, observedSign)
//    for sweep in range(2 * K + 4):                            // 26-N stencil
//        esdfSweep(esdfGrid, esdf_in, esdf_out, observedSign, voxelSize)
//        swap(esdf_in, esdf_out)
//        if nothing changed: break
//    esdf.clamp_(-R, +R)
//    if prune_unreached: esdfGrid, esdf = pruneGrid(...)
//
// Algorithm notes:
//
// Chamfer vs true Euclidean. Monotone 26-neighbour min-propagation
// produces a "chamfer" distance approximation that is bounded a few
// percent above true Euclidean at worst (this matches nvblox's default
// ESDF and FIESTA). True-Euclidean (Felzenszwalb-style separable O(N)
// SDT) is possible but doesn't compose on sparse grids without a
// dense-back-conversion pass that defeats the point.
//
// Sweep count. With 26-connectivity a wavefront propagates by at least
// one axis-aligned step per sweep, so about K sweeps reach the edge of
// the support band. The loop exits as soon as a sweep changes nothing
// (monotone min is idempotent at its fixed point) and is capped at
// `2 * K + 4`, which covers non-convex seed topology such as wavefronts
// meeting behind an obstacle.
//
// Double-buffering. We ping-pong between two contiguous fp32 sidecar
// tensors rather than trying to do in-place updates with atomicMin. A
// single in-place pass using atomicCAS on packed bits would work but
// the two-buffer approach is simpler, deterministic, and the kernel is
// memory-bound so the extra bandwidth cost is hidden.
//
// Scope. float32 CUDA + batchSize == 1 only. Multi-batch and fp64 are
// future-work lifts.

#include <fvdb/GridBatchData.h>
#include <fvdb/detail/GridBatchDataFactory.h>
#include <fvdb/detail/VbmCache.h>
#include <fvdb/detail/ops/BuildDilatedGrid.h>
#include <fvdb/detail/ops/BuildMergedGrids.h>
#include <fvdb/detail/ops/BuildPrunedGrid.h>
#include <fvdb/detail/ops/ComputeESDF.h>
#include <fvdb/detail/ops/Inject.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>
#include <nanovdb/util/cuda/Util.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace fvdb {
namespace detail {
namespace ops {

namespace {

// -----------------------------------------------------------------------
// Kernel tuning. The VBM sweep uses the grid's cached VoxelBlockManager
// (VbmCache: 128-voxel blocks) with 256-thread grid-stride launches, each
// CUDA block covering two VBM blocks, like forEachActiveVoxelVbmCUDA.
// -----------------------------------------------------------------------

constexpr int ESDF_VBM_THREADS        = 256;
constexpr int ESDF_VBM_BLOCKS_PER_CTA = ESDF_VBM_THREADS / VbmCache::kBlockWidth;
static_assert(ESDF_VBM_THREADS % VbmCache::kBlockWidth == 0,
              "each CUDA block must cover whole VBM blocks");
constexpr int ESDF_PERLEAF_THREADS = 128; // per-leaf ablation

// Sentinel for voxels the wavefront has not reached. It is far larger than
// any propagated distance, so it stays identifiable, and the final
// `clamp(-max, +max)` maps an unreached voxel to +max_distance (unknown,
// treated as free).
constexpr float kEsdfSentinel = 1.0e30f;
// Threshold used to detect "still at sentinel" inside the kernel. Any
// real propagated distance is astronomically smaller than this.
constexpr float kEsdfSentinelCheck = 0.5e30f;

// -----------------------------------------------------------------------
// Offset table for 26-neighbour stencil. Ordered so small-step offsets
// come first; not semantically meaningful (our min-propagation is
// order-invariant within a single sweep), but improves L1 hit rate on
// the self-voxel lookup since `acc.isActive(c)` touches the same leaf
// node for small offsets. 26 entries: 6 face + 12 edge + 8 corner.
// -----------------------------------------------------------------------

struct EsdfOffset {
    int dx, dy, dz;
    float weight; // ||offset||, in units of voxel_size
};

__device__ __constant__ EsdfOffset kEsdfOffsets[26] = {
    // 6 face neighbours (axis-aligned, weight = 1)
    {-1, 0, 0, 1.0f},
    {1, 0, 0, 1.0f},
    {0, -1, 0, 1.0f},
    {0, 1, 0, 1.0f},
    {0, 0, -1, 1.0f},
    {0, 0, 1, 1.0f},
    // 12 edge neighbours (face-diagonal, weight = sqrt(2) ~ 1.41421356)
    {-1, -1, 0, 1.41421356f},
    {1, -1, 0, 1.41421356f},
    {-1, 1, 0, 1.41421356f},
    {1, 1, 0, 1.41421356f},
    {-1, 0, -1, 1.41421356f},
    {1, 0, -1, 1.41421356f},
    {-1, 0, 1, 1.41421356f},
    {1, 0, 1, 1.41421356f},
    {0, -1, -1, 1.41421356f},
    {0, 1, -1, 1.41421356f},
    {0, -1, 1, 1.41421356f},
    {0, 1, 1, 1.41421356f},
    // 8 corner neighbours (vertex-diagonal, weight = sqrt(3) ~ 1.73205081)
    {-1, -1, -1, 1.73205081f},
    {1, -1, -1, 1.73205081f},
    {-1, 1, -1, 1.73205081f},
    {1, 1, -1, 1.73205081f},
    {-1, -1, 1, 1.73205081f},
    {1, -1, 1, 1.73205081f},
    {-1, 1, 1, 1.73205081f},
    {1, 1, 1, 1.73205081f},
};

// -----------------------------------------------------------------------
// Core stencil body: given self-distance `dSelf` and a neighbour query
// callable `readNeighbour(ijk+o)` (the neighbour's distance, observed
// sign and whether it is active), return the monotone-min of dSelf and
// all 26 valid neighbour propagations. The candidate magnitude is
// `|d_n| + ||offset|| * vs`, an upper bound on the distance to the
// surface by the triangle inequality whatever the neighbour's sign.
//
// Sign. `observedSign` is the voxel's own inside/outside state from the
// TSDF (-1 inside, +1 outside, 0 unobserved), and an observed voxel
// always keeps it: only its magnitude is propagated. This matches
// voxblox (which never overwrites the sign of an observed voxel) and
// nvblox (whose `is_inside` comes from the voxel's own TSDF value and
// is not propagated). Without it, a saturated or noisy voxel next to a
// closer seed of the opposite sign took that seed's sign, and the flip
// then spread through free space. Unobserved voxels have no sign of
// their own and take the sign of the neighbour that wins the min.
// -----------------------------------------------------------------------

template <typename ReadNeighbourFn>
__device__ __forceinline__ float
esdfSweepBody(float dSelf,
              int8_t observedSign,
              float voxelSize,
              float maxDistance,
              ReadNeighbourFn readNeighbour) {
    // An observed voxel's value always carries its own sign. A value of
    // the wrong sign (e.g. carried over from a previous incremental call)
    // keeps its magnitude, which is still a valid upper bound.
    float d = observedSign == 0 ? dSelf : copysignf(fabsf(dSelf), static_cast<float>(observedSign));
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        const EsdfOffset off = kEsdfOffsets[i];
        float dN;
        int8_t signN;
        bool active;
        readNeighbour(off.dx, off.dy, off.dz, dN, signN, active);
        if (!active)
            continue;
        const float dNAbs = fabsf(dN);
        if (dNAbs >= kEsdfSentinelCheck)
            continue; // neighbour not yet reached
        const float step    = off.weight * voxelSize;
        const float candAbs = dNAbs + step;
        // Distances are capped at `maxDistance`; beyond the cap only the
        // sign travels. An unreached voxel that is observed inside becomes
        // -maxDistance, so observed solid interiors deeper than the cap
        // read as occupied rather than free; the fill spreads through
        // them because each keeps its own sign. An unobserved voxel
        // becomes -maxDistance only next to a neighbour that is observed
        // inside or holds a real negative distance within the cap. It
        // does not take the fill from an unobserved neighbour that was
        // itself filled, or the fill would chain through every connected
        // unobserved voxel, around the open edge of a surface and onto
        // its free side. Other unreached voxels stay at the sentinel and
        // clamp to +maxDistance (unknown, treated as free); promoting
        // observed-outside voxels to +maxDistance here would give the
        // same output but spend a sweep per layer. The incremental path
        // resets values at the cap to the sentinel before sweeping, so it
        // recomputes these voxels the same way the one-shot path does.
        if (candAbs >= maxDistance) {
            const bool inside = observedSign != 0 ? observedSign < 0
                                                  : dN < 0.0f && (signN < 0 || dNAbs < maxDistance);
            if (inside && fabsf(d) >= kEsdfSentinelCheck) {
                d = -maxDistance;
            }
            continue;
        }
        if (candAbs < fabsf(d)) {
            // Observed voxels keep their own sign; unobserved voxels take
            // the sign of the witness neighbour.
            const bool inside = observedSign != 0 ? observedSign < 0 : dN < 0.0f;
            d                 = inside ? -candAbs : candAbs;
        }
    }
    return d;
}

// -----------------------------------------------------------------------
// Seed kernel. Iterates *input* grid voxels with a per-leaf-slot launch
// (one block per leaf, one thread per slot). For each input voxel with
// weights > threshold, writes `tsdf * truncation_distance` into the
// corresponding ESDF slot when |tsdf| < 1 - eps. A saturated voxel whose
// slot has the wrong sign gets the sentinel with the tsdf's sign. Every observed voxel also records
// its sign in `observedSign`, which the sweep never overrides; this
// happens before the dirty-mask gate, so incremental calls lock the
// signs of unchanged voxels too.
//
// The leaf scan is kept over VBM iteration because it measured faster: the
// kernel's cost is the ESDF-grid lookup per voxel, not the iteration, and
// through dispatch::forEachActiveVoxel(..., Vbm) on the cached input-grid VBM
// it was 7-10% slower (TSDF grids of 0.4M and 1.9M voxels at ~55% leaf
// occupancy, RTX PRO 6000).
// -----------------------------------------------------------------------

__global__ void
esdfSeedKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex> *__restrict__ inputGrid,
               const nanovdb::NanoGrid<nanovdb::ValueOnIndex> *__restrict__ esdfGrid,
               const float *__restrict__ tsdf,     // [inputGrid->totalActiveVoxels]
               const float *__restrict__ weights,  // [inputGrid->totalActiveVoxels]
               const bool *__restrict__ dirtyMask, // nullable; when non-null,
                                                   // only dirty voxels seed
               float *__restrict__ esdf,           // [esdfGrid->totalActiveVoxels]
               int8_t *__restrict__ observedSign,  // [esdfGrid->totalActiveVoxels]
               float truncationDistance,
               float weightThreshold,
               float saturationEps) {
    constexpr uint64_t VPL = nanovdb::OnIndexTree::LeafNodeType::NUM_VALUES;

    const int64_t leafIdx = blockIdx.x;
    const int64_t voxOff  = threadIdx.x;
    if (voxOff >= static_cast<int64_t>(VPL))
        return;

    const auto &leaf = inputGrid->tree().template getFirstNode<0>()[leafIdx];
    if (!leaf.isActive(voxOff))
        return;

    // 1-indexed pid; subtract one for torch tensor offset.
    const int64_t inputPid = static_cast<int64_t>(leaf.getValue(voxOff)) - 1;

    const float w = weights[inputPid];
    if (!(w > weightThreshold))
        return;

    // Near-surface voxels seed their signed distance. Saturated voxels are
    // observed inside or outside but farther than the truncation band. They
    // keep a value of the matching sign (a previous call's distance, so warm
    // reuse converges at once); otherwise they get the sentinel with that
    // sign, so an interior voxel the sweep never reaches still ends at
    // -max_distance.
    const float t = tsdf[inputPid];

    const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(voxOff);
    auto esdfAcc             = esdfGrid->getAccessor();
    // By construction (dilateGrid superset), ijk is always active in
    // esdfGrid; assert defensively in debug builds.
    const uint64_t esdfRaw = esdfAcc.getValue(ijk);
    if (esdfRaw == 0)
        return;
    const int64_t esdfPid = static_cast<int64_t>(esdfRaw) - 1;

    // The voxel is observed, so its inside/outside state is known.
    observedSign[esdfPid] = t < 0.0f ? int8_t(-1) : int8_t(1);

    // Dirty-mask gate: when provided, skip non-dirty voxels so the
    // wavefront only re-propagates from what actually changed this
    // frame. This is the mechanism that gives fvdb's
    // `compute_esdf_incremental` nvblox-style dirty-region update
    // scaling. When `dirtyMask == nullptr` (the default), behaves
    // as before -- seed from every near-surface voxel.
    if (dirtyMask != nullptr && !dirtyMask[inputPid])
        return;

    if (fabsf(t) < 1.0f - saturationEps) {
        esdf[esdfPid] = t * truncationDistance;
    } else if ((t < 0.0f) != (esdf[esdfPid] < 0.0f)) {
        esdf[esdfPid] = t < 0.0f ? -kEsdfSentinel : kEsdfSentinel;
    }
}

// -----------------------------------------------------------------------
// Sweep kernel (VBM path). Each group of VbmCache::kBlockWidth threads
// takes one VBM block of the grid's cached VoxelBlockManager (grid-stride),
// and each thread decodes its voxel's (leaf, offset) in registers with
// `decodeInverseMap`: one thread per active voxel, no shared memory, no
// barrier. Each thread reads its own self-distance and 26 neighbours and
// writes the monotone min to `esdfOut`. Reads from `esdfIn` only, so the
// double-buffered Jacobi update is safe.
// -----------------------------------------------------------------------

__global__ void __launch_bounds__(ESDF_VBM_THREADS)
esdfSweepVBMKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex> *__restrict__ esdfGrid,
                   const GridVbm vbm,
                   const float *__restrict__ esdfIn,
                   float *__restrict__ esdfOut,
                   const int8_t *__restrict__ observedSign,
                   float voxelSize,
                   float maxDistance,
                   int *__restrict__ dChanged) {
    using VbmT          = nanovdb::tools::cuda::VoxelBlockManager<VbmCache::kLog2BlockWidth>;
    constexpr int BW    = VbmCache::kBlockWidth;
    const int slot      = static_cast<int>(threadIdx.x) & (BW - 1);
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * ESDF_VBM_BLOCKS_PER_CTA;

    for (uint64_t b =
             static_cast<uint64_t>(blockIdx.x) * ESDF_VBM_BLOCKS_PER_CTA + threadIdx.x / BW;
         b < vbm.blockCount;
         b += step) {
        // 0-based voxel index; the grid's last VBM block can be partial.
        const uint64_t i = b * BW + slot;
        if (i >= vbm.lastOffset) {
            continue;
        }
        uint32_t leafID;
        uint16_t voxOff;
        VbmT::decodeInverseMap(esdfGrid,
                               vbm.firstLeafID[b],
                               vbm.jumpMap + b * VbmCache::kJumpMapWordCount,
                               vbm.firstOffset + b * BW,
                               slot,
                               leafID,
                               voxOff);
        if (leafID == VbmT::UnusedLeafIndex) {
            continue; // defensive; i < lastOffset makes this unreachable
        }

        const auto &leaf         = esdfGrid->tree().template getFirstNode<0>()[leafID];
        const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(voxOff);
        auto acc                 = esdfGrid->getAccessor();
        // Sequential OnIndex: the decoded voxel's value index is i + 1.
        const int64_t selfPid = static_cast<int64_t>(i);

        const float dSelf = esdfIn[selfPid];

        const float dNew = esdfSweepBody(
            dSelf,
            observedSign[selfPid],
            voxelSize,
            maxDistance,
            [&](int dx, int dy, int dz, float &dOut, int8_t &signOut, bool &activeOut) {
                const nanovdb::Coord c = ijk + nanovdb::Coord(dx, dy, dz);
                if (!acc.isActive(c)) {
                    activeOut = false;
                    return;
                }
                const int64_t pid = static_cast<int64_t>(acc.getValue(c)) - 1;
                dOut              = esdfIn[pid];
                signOut           = observedSign[pid];
                activeOut         = true;
            });

        esdfOut[selfPid] = dNew;
        // Signal fixed-point detection: if this voxel's value changed,
        // the host-side loop will run another sweep. Race-free: all
        // threads write the same value (1) and we only read *dChanged
        // after the kernel completes. The comparison is exact because
        // `esdfSweepBody` only writes a new `d` via assignment and
        // starts at `d = dSelf`; if no neighbour won the min, `dNew`
        // equals `dSelf` bit-for-bit.
        if (dNew != dSelf) {
            dChanged[0] = 1;
        }
    }
}

// -----------------------------------------------------------------------
// Sweep kernel (per-leaf-slot ablation path). One CUDA block per leaf;
// 512 threads iterate every slot in that leaf, skipping inactive ones.
// Same inner body as the VBM kernel. Selected with `use_vbm=False`, for
// comparing VBM iteration against per-leaf iteration on this stencil.
// -----------------------------------------------------------------------

__global__ void
esdfSweepPerLeafKernel(nanovdb::NanoGrid<nanovdb::ValueOnIndex> *__restrict__ esdfGrid,
                       const float *__restrict__ esdfIn,
                       float *__restrict__ esdfOut,
                       const int8_t *__restrict__ observedSign,
                       float voxelSize,
                       float maxDistance,
                       int *__restrict__ dChanged) {
    constexpr uint64_t VPL = nanovdb::OnIndexTree::LeafNodeType::NUM_VALUES;

    const int64_t leafIdx = blockIdx.x;
    // Each thread handles VPL / blockDim.x slots if VPL > blockDim.x.
    // For VPL = 512 and ESDF_PERLEAF_THREADS = 128, that's 4 slots/thread.
    for (int64_t voxOff = threadIdx.x; voxOff < static_cast<int64_t>(VPL); voxOff += blockDim.x) {
        const auto &leaf = esdfGrid->tree().template getFirstNode<0>()[leafIdx];
        if (!leaf.isActive(voxOff))
            continue;

        const int64_t selfPid    = static_cast<int64_t>(leaf.getValue(voxOff)) - 1;
        const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(voxOff);
        auto acc                 = esdfGrid->getAccessor();

        const float dSelf = esdfIn[selfPid];
        const float dNew  = esdfSweepBody(
            dSelf,
            observedSign[selfPid],
            voxelSize,
            maxDistance,
            [&](int dx, int dy, int dz, float &dOut, int8_t &signOut, bool &activeOut) {
                const nanovdb::Coord c = ijk + nanovdb::Coord(dx, dy, dz);
                if (!acc.isActive(c)) {
                    activeOut = false;
                    return;
                }
                const int64_t pid = static_cast<int64_t>(acc.getValue(c)) - 1;
                dOut              = esdfIn[pid];
                signOut           = observedSign[pid];
                activeOut         = true;
            });
        esdfOut[selfPid] = dNew;
        if (dNew != dSelf) {
            dChanged[0] = 1;
        }
    }
}

// -----------------------------------------------------------------------
// Shared sweep-and-finalize helper. Runs up to 2*dilateAmount + 4 sweeps
// of the chosen iteration kernel (VBM or per-leaf-slot), stopping early
// once a sweep changes nothing, then clamps
// magnitudes to [-maxDist, +maxDist], then optionally prunes voxels
// still saturated at the cap.
//
// Takes a pre-allocated `esdfInit` sidecar that is assumed to already
// hold the correct initial values for this run:
//   - one-shot: sentinel + seeded from TSDF
//   - incremental: sentinel + injected prev_esdf + seeded from TSDF
//
// The returned grid is either `esdfGrid` itself or the pruned subset.
// The returned tensor has `(*returned_grid).totalVoxels` entries.
// -----------------------------------------------------------------------

std::tuple<c10::intrusive_ptr<GridBatchData>, torch::Tensor>
runEsdfSweepsAndFinalize(const c10::intrusive_ptr<GridBatchData> &esdfGrid,
                         torch::Tensor esdfInit,
                         torch::Tensor observedSign,
                         float voxelSizeF,
                         int64_t dilateAmount,
                         float maxDistF,
                         bool prune_unreached,
                         bool use_vbm,
                         at::cuda::CUDAStream stream) {
    const int64_t esdfVoxels = esdfGrid->totalVoxels();
    auto i32Opts = torch::TensorOptions().dtype(torch::kInt32).device(esdfInit.device());

    auto *esdfDeviceGrid = esdfGrid->deviceGridPtrAt(0);
    TORCH_CHECK(esdfDeviceGrid != nullptr, "computeESDF: null esdf grid");

    // Double-buffered Jacobi. `esdfInit` is the first read; `esdfB`
    // receives the first write; they swap each sweep. `esdfB` can be
    // uninitialized: every sweep writes `esdfOut[selfPid]` for every
    // active voxel before the buffers swap, so no sweep ever reads a
    // slot the previous sweep didn't write.
    torch::Tensor esdfB    = torch::empty_like(esdfInit);
    torch::Tensor *esdfIn  = &esdfInit;
    torch::Tensor *esdfOut = &esdfB;

    // Fixed-point early termination: each sweep, the kernel sets
    // `*dChanged = 1` whenever any voxel's value updates. After the
    // kernel completes we sync-read the flag; if zero, the wavefront
    // has converged and we break. This is load-bearing for the
    // warm-reuse case (incremental on unchanged TSDF should exit
    // after 1 sweep with ~3 ms cost, not run all 2K+4 sweeps). It
    // also reduces cold cost on typical workloads where convergence
    // happens in ~K sweeps rather than 2K+4.
    torch::Tensor changedFlag = torch::zeros({1}, i32Opts);

    // Hard upper bound on sweeps: 2K+4 covers worst-case opposite-
    // corner propagation. The early-exit loop will usually terminate
    // far before reaching this cap on warm-reuse and at ~K on cold
    // builds where the wavefront is compact.
    const int numSweepsMax = static_cast<int>(dilateAmount) * 2 + 4;

    if (use_vbm) {
        // The grid's cached VBM, built on the current stream at first use
        // (this one), and kept with the returned grid when not pruned.
        const GridVbm vbm = esdfGrid->vbmAt(0);
        TORCH_CHECK(vbm.lastOffset == static_cast<uint64_t>(esdfVoxels),
                    "computeESDF: VBM does not cover the ESDF grid");
        const uint64_t ctas =
            (uint64_t(vbm.blockCount) + ESDF_VBM_BLOCKS_PER_CTA - 1) / ESDF_VBM_BLOCKS_PER_CTA;
        const auto nCtas = static_cast<unsigned int>(
            std::min<uint64_t>(ctas, std::numeric_limits<int32_t>::max()));

        for (int sweep = 0; sweep < numSweepsMax; ++sweep) {
            changedFlag.zero_();
            esdfSweepVBMKernel<<<nCtas, ESDF_VBM_THREADS, 0, stream.stream()>>>(
                esdfDeviceGrid,
                vbm,
                esdfIn->data_ptr<float>(),
                esdfOut->data_ptr<float>(),
                observedSign.data_ptr<int8_t>(),
                voxelSizeF,
                maxDistF,
                changedFlag.data_ptr<int32_t>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            std::swap(esdfIn, esdfOut);
            // .item() is a sync + host-device copy (~30 us). Each
            // sweep is ~3-10 ms at our scales, so the overhead is
            // ~1%. Break early when the wavefront has converged.
            if (changedFlag.item<int32_t>() == 0) {
                break;
            }
        }
    } else {
        const int64_t esdfLeaves = esdfGrid->totalLeaves();
        for (int sweep = 0; sweep < numSweepsMax; ++sweep) {
            changedFlag.zero_();
            esdfSweepPerLeafKernel<<<static_cast<unsigned int>(esdfLeaves),
                                     static_cast<unsigned int>(ESDF_PERLEAF_THREADS),
                                     0,
                                     stream.stream()>>>(esdfDeviceGrid,
                                                        esdfIn->data_ptr<float>(),
                                                        esdfOut->data_ptr<float>(),
                                                        observedSign.data_ptr<int8_t>(),
                                                        voxelSizeF,
                                                        maxDistF,
                                                        changedFlag.data_ptr<int32_t>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            std::swap(esdfIn, esdfOut);
            if (changedFlag.item<int32_t>() == 0) {
                break;
            }
        }
    }

    // The sign sidecar is only read by the sweeps.
    observedSign.reset();

    // In-place clamp: allocating a third sidecar here (while both
    // ping-pong buffers are still alive) was the ESDF-phase memory
    // peak. `esdfIn` is one of the two function-local buffers, so
    // clamping in place is safe; both were born contiguous.
    torch::Tensor esdfFinal = esdfIn->clamp_(-maxDistF, maxDistF);

    if (!prune_unreached) {
        return {esdfGrid, esdfFinal};
    }

    torch::Tensor keepMask = esdfFinal.abs() < maxDistF;
    auto idxOpts = torch::TensorOptions().dtype(fvdb::JIdxScalarType).device(esdfInit.device());
    auto jidx    = torch::empty({0}, idxOpts);
    auto jlidx   = torch::empty({0, 1}, idxOpts);
    auto keepMaskJagged =
        JaggedTensor::from_data_indices_and_list_ids(keepMask, jidx, jlidx, /*num_tensors=*/1);
    auto prunedGrid          = pruneGrid(*esdfGrid, keepMaskJagged);
    torch::Tensor prunedEsdf = esdfFinal.masked_select(keepMask);
    return {prunedGrid, prunedEsdf};
}

} // anonymous namespace

// -----------------------------------------------------------------------
// Public entry point: one-shot.
// -----------------------------------------------------------------------

std::tuple<c10::intrusive_ptr<GridBatchData>, torch::Tensor>
computeESDF(const GridBatchData &gridBatch,
            const torch::Tensor &tsdf,
            const torch::Tensor &weights,
            double truncation_distance,
            double max_distance,
            double weight_threshold,
            bool prune_unreached,
            bool use_vbm) {
    // ------------------ Shape / dtype / scope checks ------------------

    TORCH_CHECK_VALUE(gridBatch.batchSize() == 1,
                      "computeESDF: batchSize must be 1, got ",
                      gridBatch.batchSize());
    TORCH_CHECK(tsdf.device() == gridBatch.device() && weights.device() == gridBatch.device(),
                "computeESDF: tsdf and weights must be on the grid's device");
    TORCH_CHECK(tsdf.is_cuda(), "computeESDF: tsdf and weights must be CUDA tensors");
    gridBatch.checkDevice(tsdf);
    gridBatch.checkDevice(weights);

    TORCH_CHECK_VALUE(tsdf.dim() == 1 && weights.dim() == 1,
                      "computeESDF: tsdf and weights must be 1-D, got dims (",
                      tsdf.dim(),
                      ",",
                      weights.dim(),
                      ")");
    TORCH_CHECK_VALUE(tsdf.size(0) == gridBatch.totalVoxels() &&
                          weights.size(0) == gridBatch.totalVoxels(),
                      "computeESDF: tsdf/weights size must match totalVoxels (",
                      gridBatch.totalVoxels(),
                      "), got tsdf=",
                      tsdf.size(0),
                      " weights=",
                      weights.size(0));

    TORCH_CHECK_TYPE(tsdf.scalar_type() == torch::kFloat32,
                     "computeESDF: only float32 tsdf is supported");
    TORCH_CHECK_TYPE(weights.scalar_type() == torch::kFloat32,
                     "computeESDF: only float32 weights are supported");

    TORCH_CHECK_VALUE(truncation_distance > 0.0,
                      "computeESDF: truncation_distance must be > 0, got ",
                      truncation_distance);
    TORCH_CHECK_VALUE(
        max_distance > 0.0, "computeESDF: max_distance must be > 0, got ", max_distance);

    c10::cuda::CUDAGuard guard(tsdf.device());
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream(tsdf.device().index());

    // Cast configuration to fp32 for kernel use.
    const float truncF   = static_cast<float>(truncation_distance);
    const float maxDistF = static_cast<float>(max_distance);
    const float threshF  = static_cast<float>(weight_threshold);
    const float saturEps = 1.0e-5f; // "|tsdf| < 1" margin for float stability

    // Voxel size: single-batch, isotropic expected. Use the minimum axis
    // to drive chamfer step length; TSDF convention assumes isotropic.
    std::vector<nanovdb::Vec3d> voxSizes, origins;
    gridBatch.gridVoxelSizesAndOrigins(voxSizes, origins);
    TORCH_CHECK_VALUE(voxSizes.size() == 1, "computeESDF: expected single-batch voxel size");
    const double vsX = voxSizes[0][0];
    const double vsY = voxSizes[0][1];
    const double vsZ = voxSizes[0][2];
    TORCH_CHECK_VALUE(std::fabs(vsX - vsY) < 1e-9 && std::fabs(vsX - vsZ) < 1e-9,
                      "computeESDF: anisotropic voxels are not supported (",
                      vsX,
                      ", ",
                      vsY,
                      ", ",
                      vsZ,
                      ")");
    const float voxelSizeF = static_cast<float>(vsX);

    auto floatOpts = torch::TensorOptions().dtype(torch::kFloat32).device(tsdf.device());

    // ------------------ Step 1: build ESDF support topology ------------------

    const int64_t dilateAmount = static_cast<int64_t>(std::ceil(max_distance / vsX)) + 1;
    auto esdfGrid              = dilateGrid(gridBatch, std::vector<int64_t>{dilateAmount});
    const int64_t esdfVoxels   = esdfGrid->totalVoxels();

    if (esdfVoxels == 0) {
        // Input grid was empty; return empty ESDF.
        torch::Tensor emptyEsdf = torch::empty({0}, floatOpts);
        return {esdfGrid, emptyEsdf};
    }

    // ------------------ Step 2: allocate + fill-sentinel ESDF ----------------

    torch::Tensor esdfA = torch::full({esdfVoxels}, kEsdfSentinel, floatOpts);
    // Per-voxel observed sign (-1 inside, +1 outside, 0 unobserved), set by
    // the seed kernel and read by the sweeps.
    torch::Tensor observedSign = torch::zeros({esdfVoxels}, floatOpts.dtype(torch::kInt8));

    // ------------------ Step 3: seed from input TSDF ------------------------

    auto *inputDeviceGrid = gridBatch.deviceGridPtrAt(0);
    auto *esdfDeviceGrid  = esdfGrid->deviceGridPtrAt(0);
    TORCH_CHECK(inputDeviceGrid != nullptr, "computeESDF: null input grid");
    TORCH_CHECK(esdfDeviceGrid != nullptr, "computeESDF: null esdf grid");

    {
        const int64_t inputLeaves = gridBatch.totalLeaves();
        if (inputLeaves > 0) {
            // One-shot compute has no dirty-mask concept (it seeds
            // from every near-surface voxel unconditionally). Pass
            // nullptr. The kernel indexes the sidecars directly, so
            // they must be contiguous.
            const torch::Tensor tsdfC    = tsdf.contiguous();
            const torch::Tensor weightsC = weights.contiguous();
            esdfSeedKernel<<<static_cast<unsigned int>(inputLeaves),
                             static_cast<unsigned int>(
                                 nanovdb::OnIndexTree::LeafNodeType::NUM_VALUES),
                             0,
                             stream.stream()>>>(inputDeviceGrid,
                                                esdfDeviceGrid,
                                                tsdfC.data_ptr<float>(),
                                                weightsC.data_ptr<float>(),
                                                /*dirtyMask=*/nullptr,
                                                esdfA.data_ptr<float>(),
                                                observedSign.data_ptr<int8_t>(),
                                                truncF,
                                                threshF,
                                                saturEps);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    // ------------------ Step 4-5: sweeps + clamp + prune ---------------------

    return runEsdfSweepsAndFinalize(esdfGrid,
                                    std::move(esdfA),
                                    std::move(observedSign),
                                    voxelSizeF,
                                    dilateAmount,
                                    maxDistF,
                                    prune_unreached,
                                    use_vbm,
                                    stream);
}

// -----------------------------------------------------------------------
// Public entry point: incremental.
// -----------------------------------------------------------------------

std::tuple<c10::intrusive_ptr<GridBatchData>, torch::Tensor>
computeESDFIncremental(const GridBatchData &gridBatch,
                       const torch::Tensor &tsdf,
                       const torch::Tensor &weights,
                       const GridBatchData &prevEsdfGrid,
                       const torch::Tensor &prevEsdf,
                       double truncation_distance,
                       double max_distance,
                       double weight_threshold,
                       bool prune_unreached,
                       bool use_vbm,
                       const torch::Tensor &dirtyMask) {
    // ------------------ Shape / dtype / scope checks ------------------

    TORCH_CHECK_VALUE(gridBatch.batchSize() == 1 && prevEsdfGrid.batchSize() <= 1,
                      "computeESDFIncremental: batchSize must be 1");
    TORCH_CHECK(tsdf.device() == gridBatch.device() && weights.device() == gridBatch.device() &&
                    prevEsdf.device() == gridBatch.device(),
                "computeESDFIncremental: all tensors must be on the grid's device");
    TORCH_CHECK(tsdf.is_cuda(), "computeESDFIncremental: all tensors must be CUDA");
    gridBatch.checkDevice(tsdf);
    gridBatch.checkDevice(weights);
    TORCH_CHECK_VALUE(tsdf.dim() == 1 && weights.dim() == 1 && prevEsdf.dim() == 1,
                      "computeESDFIncremental: tsdf/weights/prevEsdf must be 1-D");
    TORCH_CHECK_VALUE(tsdf.size(0) == gridBatch.totalVoxels() &&
                          weights.size(0) == gridBatch.totalVoxels(),
                      "computeESDFIncremental: tsdf/weights size must match "
                      "current grid.totalVoxels (",
                      gridBatch.totalVoxels(),
                      ")");
    TORCH_CHECK_VALUE(prevEsdf.size(0) == prevEsdfGrid.totalVoxels(),
                      "computeESDFIncremental: prevEsdf size (",
                      prevEsdf.size(0),
                      ") must match prevEsdfGrid.totalVoxels (",
                      prevEsdfGrid.totalVoxels(),
                      ")");
    TORCH_CHECK_TYPE(tsdf.scalar_type() == torch::kFloat32 &&
                         weights.scalar_type() == torch::kFloat32 &&
                         prevEsdf.scalar_type() == torch::kFloat32,
                     "computeESDFIncremental: only float32 is supported");
    TORCH_CHECK_VALUE(truncation_distance > 0.0,
                      "computeESDFIncremental: truncation_distance must be > 0");
    TORCH_CHECK_VALUE(max_distance > 0.0, "computeESDFIncremental: max_distance must be > 0");

    const bool hasDirtyMask = dirtyMask.defined() && dirtyMask.numel() > 0;
    if (hasDirtyMask) {
        TORCH_CHECK_VALUE(dirtyMask.scalar_type() == torch::kBool,
                          "computeESDFIncremental: dirty_mask must be bool");
        // The seed kernel reads one flag per voxel from the raw pointer, so
        // a [N, k] mask would silently use the first N flattened entries.
        TORCH_CHECK_VALUE(dirtyMask.dim() == 1,
                          "computeESDFIncremental: dirty_mask must be 1-D, got ",
                          dirtyMask.dim(),
                          " dims");
        TORCH_CHECK_VALUE(dirtyMask.size(0) == gridBatch.totalVoxels(),
                          "computeESDFIncremental: dirty_mask size (",
                          dirtyMask.size(0),
                          ") must equal gridBatch.totalVoxels (",
                          gridBatch.totalVoxels(),
                          ")");
        TORCH_CHECK(dirtyMask.device() == tsdf.device(),
                    "computeESDFIncremental: dirty_mask must be on same "
                    "device as tsdf");
    }
    // An all-false dirty mask seeds nothing, so every voxel inherits its
    // previous value and the sweep re-applies this call's max_distance.

    // Fall through to one-shot when there's no previous state. Keeps
    // the first-frame-of-a-session code path trivial.
    if (prevEsdfGrid.totalVoxels() == 0) {
        return computeESDF(gridBatch,
                           tsdf,
                           weights,
                           truncation_distance,
                           max_distance,
                           weight_threshold,
                           prune_unreached,
                           use_vbm);
    }

    c10::cuda::CUDAGuard guard(tsdf.device());
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream(tsdf.device().index());

    const float truncF   = static_cast<float>(truncation_distance);
    const float maxDistF = static_cast<float>(max_distance);
    const float threshF  = static_cast<float>(weight_threshold);
    const float saturEps = 1.0e-5f;

    std::vector<nanovdb::Vec3d> voxSizes, origins;
    gridBatch.gridVoxelSizesAndOrigins(voxSizes, origins);
    TORCH_CHECK_VALUE(voxSizes.size() == 1,
                      "computeESDFIncremental: expected single-batch voxel size");
    const double vsX = voxSizes[0][0];
    TORCH_CHECK_VALUE(std::fabs(vsX - voxSizes[0][1]) < 1e-9 &&
                          std::fabs(vsX - voxSizes[0][2]) < 1e-9,
                      "computeESDFIncremental: anisotropic voxels not supported");
    // The previous ESDF is carried over by ijk (merge + inject), so its
    // grid must share the current grid's index space: same device, same
    // voxel size on every axis, and same origin. Otherwise every carried
    // value lands in the wrong voxel, and since the sweep only lowers
    // distances, a too-small wrong value is never corrected. Callers who
    // change the grid's frame should reset to one-shot.
    TORCH_CHECK_VALUE(prevEsdfGrid.device() == gridBatch.device(),
                      "computeESDFIncremental: prevEsdfGrid must be on the grid's device (",
                      gridBatch.device(),
                      ")");
    std::vector<nanovdb::Vec3d> prevVoxSizes, prevOrigins;
    prevEsdfGrid.gridVoxelSizesAndOrigins(prevVoxSizes, prevOrigins);
    TORCH_CHECK_VALUE(prevVoxSizes.size() == 1 && prevOrigins.size() == 1,
                      "computeESDFIncremental: expected a single-grid prevEsdfGrid");
    const double frameTol = 1e-6 * vsX;
    for (int a = 0; a < 3; ++a) {
        TORCH_CHECK_VALUE(std::fabs(prevVoxSizes[0][a] - voxSizes[0][a]) < frameTol,
                          "computeESDFIncremental: prevEsdfGrid voxel_size (",
                          prevVoxSizes[0][0],
                          ", ",
                          prevVoxSizes[0][1],
                          ", ",
                          prevVoxSizes[0][2],
                          ") must match current grid voxel_size (",
                          voxSizes[0][0],
                          ", ",
                          voxSizes[0][1],
                          ", ",
                          voxSizes[0][2],
                          ")");
        TORCH_CHECK_VALUE(std::fabs(prevOrigins[0][a] - origins[0][a]) < frameTol,
                          "computeESDFIncremental: prevEsdfGrid origin (",
                          prevOrigins[0][0],
                          ", ",
                          prevOrigins[0][1],
                          ", ",
                          prevOrigins[0][2],
                          ") must match current grid origin (",
                          origins[0][0],
                          ", ",
                          origins[0][1],
                          ", ",
                          origins[0][2],
                          ")");
    }
    const float voxelSizeF = static_cast<float>(vsX);

    auto floatOpts = torch::TensorOptions().dtype(torch::kFloat32).device(tsdf.device());

    // ------------------ Step 1: build union ESDF support topology ------------

    const int64_t dilateAmount = static_cast<int64_t>(std::ceil(max_distance / vsX)) + 1;
    auto dilated               = dilateGrid(gridBatch, std::vector<int64_t>{dilateAmount});
    // Merge with the previous ESDF grid so voxels that were in the
    // previous support but fall outside the current TSDF's dilation
    // are still carried over (monotone scene assumption: previously-
    // known ESDF values shouldn't disappear just because the TSDF
    // shell shifted in this frame).
    auto esdfGrid = mergeGrids(*dilated, prevEsdfGrid);
    // The dilated grid is only an input to the merge; release it now
    // so it doesn't coexist with the merged grid and both fp32
    // sidecars for the whole sweep phase.
    dilated.reset();
    const int64_t esdfVoxels = esdfGrid->totalVoxels();

    if (esdfVoxels == 0) {
        return {esdfGrid, torch::empty({0}, floatOpts)};
    }

    // ------------------ Step 2: sentinel-fill + inject prev_esdf -------------

    torch::Tensor esdfInit = torch::full({esdfVoxels}, kEsdfSentinel, floatOpts);
    {
        // Inject previous ESDF values into their (possibly-shifted)
        // slot positions in the merged grid. `ops::inject` copies only
        // the ijk-overlapping voxels and leaves the rest (sentinel)
        // untouched.
        JaggedTensor dstJt = esdfGrid->jaggedTensor(esdfInit);
        JaggedTensor srcJt = prevEsdfGrid.jaggedTensor(prevEsdf);
        ops::inject(*esdfGrid, prevEsdfGrid, dstJt, srcJt);
        esdfInit = dstJt.jdata();
    }

    // Reset voxels saturated at the previous call's max_distance cap
    // back to sentinel. Three reasons:
    //
    // (1) The clamped output from a previous `compute_esdf` call loses
    //     the distinction between "reached at exactly max_distance" and
    //     "unreached (sentinel)" voxels -- both appear as
    //     `+/-max_distance` in the prev tensor. Without this reset, the
    //     injected `+max_distance` values would be treated as "reached
    //     witnesses" by this frame's wavefront. Converting them back
    //     to sentinel lets the current-frame sweep correctly
    //     re-propagate into previously-unreached regions.
    //
    // (2) A surviving prev value at e.g. `-max_distance + epsilon`
    //     (|d| < max_distance so it survives this reset) would,
    //     without the propagation cap in `esdfSweepBody`, cascade its
    //     negative sign arbitrarily far across successive sweeps. The
    //     `candAbs >= maxDistance` guard in the sweep kernel now
    //     prevents this; here we just normalize the "exactly-at-cap"
    //     boundary values to the sentinel of the same sign, so they don't
    //     act as phantom witnesses but interior voxels stay negative.
    //
    // (3) The cap may have grown since the previous call. Values clamped
    //     to the old, smaller cap are not distances, and the min-only
    //     sweep can never raise them, so they must be reset too. The
    //     previous cap is not passed in, but the clamp guarantees no
    //     previous value exceeds it, so `max|prevEsdf|` is the old cap
    //     whenever any voxel was saturated. When none was, it is the
    //     largest reached distance, and resetting those voxels is the
    //     edge case below. The reset threshold is therefore
    //     `min(max_distance, max|prevEsdf|)`.
    //
    // Edge case: voxels that genuinely were at exactly the threshold
    // get converted too, but they'll be re-derived correctly by the
    // wavefront from neighbouring seeded voxels with the same accuracy
    // as a one-shot call.
    {
        // `amax`/`amin` instead of `abs().max()` avoid a full fp32 temp,
        // and the threshold stays a 0-dim device tensor, so there is no
        // host sync. Two sign-aware comparisons instead of
        // `abs().ge(...)` for the same reason: each comparison only
        // allocates a 1-byte bool mask (sequentially, so they don't
        // stack). The sentinel itself is >= the threshold, so
        // already-sentinel voxels are a harmless self-assignment.
        const torch::Tensor prevCap   = torch::maximum(prevEsdf.amax(), prevEsdf.amin().neg());
        const torch::Tensor threshold = prevCap.clamp_max(maxDistF);
        esdfInit.masked_fill_(esdfInit.ge(threshold), kEsdfSentinel);
        esdfInit.masked_fill_(esdfInit.le(threshold.neg()), -kEsdfSentinel);
    }

    // Per-voxel observed sign (-1 inside, +1 outside, 0 unobserved), set by
    // the seed kernel from the current TSDF and read by the sweeps.
    torch::Tensor observedSign = torch::zeros({esdfVoxels}, floatOpts.dtype(torch::kInt8));

    // ------------------ Step 3: seed from current TSDF ----------------------

    auto *inputDeviceGrid = gridBatch.deviceGridPtrAt(0);
    auto *esdfDeviceGrid  = esdfGrid->deviceGridPtrAt(0);
    TORCH_CHECK(inputDeviceGrid != nullptr && esdfDeviceGrid != nullptr,
                "computeESDFIncremental: null device grid");

    const int64_t inputLeaves = gridBatch.totalLeaves();
    if (inputLeaves > 0) {
        // Current-frame seed writes unconditionally (at the voxels it
        // visits), which is correct: seeds are by definition exact
        // signed distances. The dirty-mask gate (when provided) limits
        // which voxels are visited at all -- non-dirty voxels inherit
        // whatever they had in `prevEsdf` (via the inject+restore
        // above). Monotone-min correctness is preserved under the
        // existing "distances can decrease but not grow" assumption.
        // The kernel indexes the sidecars and mask directly, so they must be
        // contiguous.
        const torch::Tensor tsdfC      = tsdf.contiguous();
        const torch::Tensor weightsC   = weights.contiguous();
        const torch::Tensor dirtyMaskC = hasDirtyMask ? dirtyMask.contiguous() : dirtyMask;
        const bool *dirtyMaskPtr       = hasDirtyMask ? dirtyMaskC.data_ptr<bool>() : nullptr;
        esdfSeedKernel<<<static_cast<unsigned int>(inputLeaves),
                         static_cast<unsigned int>(nanovdb::OnIndexTree::LeafNodeType::NUM_VALUES),
                         0,
                         stream.stream()>>>(inputDeviceGrid,
                                            esdfDeviceGrid,
                                            tsdfC.data_ptr<float>(),
                                            weightsC.data_ptr<float>(),
                                            dirtyMaskPtr,
                                            esdfInit.data_ptr<float>(),
                                            observedSign.data_ptr<int8_t>(),
                                            truncF,
                                            threshF,
                                            saturEps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // ------------------ Step 4-5: sweeps + clamp + prune --------------------

    return runEsdfSweepsAndFinalize(esdfGrid,
                                    std::move(esdfInit),
                                    std::move(observedSign),
                                    voxelSizeF,
                                    dilateAmount,
                                    maxDistF,
                                    prune_unreached,
                                    use_vbm,
                                    stream);
}

} // namespace ops
} // namespace detail
} // namespace fvdb
