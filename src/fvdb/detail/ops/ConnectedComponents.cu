// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include <fvdb/BuilderResource.h>
#include <fvdb/GridBatchData.h>
#include <fvdb/JaggedTensor.h>
#include <fvdb/detail/ops/ActiveGridCoords.h>
#include <fvdb/detail/ops/BuildPrunedGrid.h>
#include <fvdb/detail/ops/ConnectedComponents.h>
#include <fvdb/detail/ops/IjkToIndex.h>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/cuda/StreamOrdering.h>
#include <fvdb/detail/utils/nanovdb/ActiveVoxelIterator.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/tools/cuda/ConnectedComponents.cuh>

#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace fvdb::detail::ops {

namespace {

/// Labels of every voxel of @p batchHdl (int64, shape (totalVoxels,), on the batch's device) and
/// each grid's component count (int64, shape (batchSize,), on the CPU).
template <torch::DeviceType>
std::pair<torch::Tensor, torch::Tensor> labelAllVoxels(const GridBatchData &batchHdl);

template <>
std::pair<torch::Tensor, torch::Tensor>
labelAllVoxels<torch::kCUDA>(const GridBatchData &batchHdl) {
    const torch::Device device = batchHdl.device();
    c10::cuda::CUDAGuard deviceGuard(device);
    const cudaStream_t stream = storageStream(device); // the current torch stream

    const int64_t batchSize = batchHdl.batchSize();
    torch::Tensor labels =
        torch::empty({batchHdl.totalVoxels()}, torch::dtype(torch::kInt64).device(device));
    torch::Tensor counts = torch::zeros({batchSize}, torch::dtype(torch::kInt64));
    auto countsAcc       = counts.accessor<int64_t, 1>();

    using CCOp = nanovdb::tools::cuda::ConnectedComponents<nanovdb::ValueOnIndex, BuilderResource>;
    static_assert(sizeof(CCOp::ComponentLabelT) == sizeof(int32_t),
                  "the labels are read as int32, whose -1 is NanoVDB's all-ones sentinel");
    for (int64_t bi = 0; bi < batchSize; ++bi) {
        const int64_t numVoxels = batchHdl.numVoxelsAt(bi);
        if (numVoxels == 0) {
            continue;
        }
        // NanoVDB's labels are 32-bit, and are read below as int32, whose -1 is its sentinel.
        TORCH_CHECK_VALUE(numVoxels < int64_t(std::numeric_limits<int32_t>::max()),
                          "connected_components supports grids of fewer than 2^31 - 1 voxels, got ",
                          numVoxels);
        const nanovdb::OnIndexGrid *grid = batchHdl.deviceGridPtrAt(bi);
        TORCH_CHECK(grid, "Grid is null");

        CCOp op(grid, stream);
        op.setVerbose(0);
        // Synchronizes the stream before returning. The label buffer is indexed by value index,
        // whose slot 0 is the background, so voxel v of the grid (0-based) is slot v + 1.
        // NanoVDB documents only dense ids, but ranks components by their lowest slot (leaf order,
        // then lowest voxel within the leaf), which for the grids fVDB accepts, whose value indices
        // ascend with leaf order (isVoxelBlockManagerCompatible), is their lowest voxel index.
        // test_matches_reference checks this numbering.
        auto result       = op.getVoxelLabelsAndCount();
        auto &voxelLabels = result.first;
        // One slot per value index: exactly the active voxels plus the background slot. NanoVDB
        // checks this only in debug builds, and a different layout would be read out of bounds.
        TORCH_CHECK(int64_t(voxelLabels.size()) == numVoxels + 1,
                    "connected_components: expected ",
                    numVoxels + 1,
                    " label slots for grid ",
                    bi,
                    ", got ",
                    voxelLabels.size());
        const torch::Tensor slots = torch::from_blob(
            voxelLabels.data() + 1, {numVoxels}, torch::dtype(torch::kInt32).device(device));
        // Enqueued on `stream` ahead of the label buffer's stream-ordered free.
        labels.narrow(0, batchHdl.cumVoxelsAt(bi), numVoxels).copy_(slots);
        countsAcc[bi] = int64_t(result.second);
    }
    return {labels, counts};
}

template <>
std::pair<torch::Tensor, torch::Tensor>
labelAllVoxels<torch::kCPU>(const GridBatchData &batchHdl) {
    const int64_t batchSize = batchHdl.batchSize();
    torch::Tensor labels    = torch::empty({batchHdl.totalVoxels()}, torch::dtype(torch::kInt64));
    torch::Tensor counts    = torch::zeros({batchSize}, torch::dtype(torch::kInt64));
    auto labelsAcc          = labels.accessor<int64_t, 1>();
    auto countsAcc          = counts.accessor<int64_t, 1>();

    std::vector<int64_t> parent;
    for (int64_t bi = 0; bi < batchSize; ++bi) {
        const int64_t numVoxels = batchHdl.numVoxelsAt(bi);
        const int64_t start     = batchHdl.cumVoxelsAt(bi);
        if (numVoxels == 0) {
            continue;
        }
        const nanovdb::OnIndexGrid *grid = batchHdl.hostGridPtrAt(bi);
        TORCH_CHECK(grid, "Grid is null");
        auto acc = grid->getAccessor();

        // Union-find over the grid's voxel indices whose root is always its tree's lowest index,
        // so numbering roots in index order numbers components by their first voxel.
        parent.resize(numVoxels);
        std::iota(parent.begin(), parent.end(), int64_t(0));
        auto find = [&parent](int64_t v) {
            while (parent[v] != v) {
                parent[v] = parent[parent[v]];
                v         = parent[v];
            }
            return v;
        };
        for (auto it = ActiveVoxelIterator<-1>(grid->tree()); it.isValid(); it++) {
            const nanovdb::Coord ijk = it->first;
            const int64_t v          = int64_t(it->second);
            for (int axis = 0; axis < 3; ++axis) {
                nanovdb::Coord nb = ijk;
                nb[axis] += 1;
                if (!acc.isActive(nb)) {
                    continue;
                }
                const int64_t a = find(v);
                const int64_t b = find(int64_t(acc.getValue(nb)) - 1);
                if (a != b) {
                    parent[std::max(a, b)] = std::min(a, b);
                }
            }
        }
        int64_t count = 0;
        for (int64_t v = 0; v < numVoxels; ++v) {
            const int64_t root = find(v);
            // A root precedes every other voxel of its component, so its label is already set.
            labelsAcc[start + v] = root == v ? count++ : labelsAcc[start + root];
        }
        countsAcc[bi] = count;
    }
    return {labels, counts};
}

/// Returns @p labels, as labelAllVoxels returns them for @p batchHdl, renumbered so that each
/// grid's components follow the order of their lowest @p sourceIndex: the int64 index of each
/// voxel in a source batch whose grids' indices ascend from one grid to the next. Used for a
/// pruned batch, whose voxel order can differ from the source grid's leaf order.
torch::Tensor
renumberBySourceIndex(const GridBatchData &batchHdl,
                      const torch::Tensor &labels,
                      const torch::Tensor &counts,
                      const torch::Tensor &sourceIndex) {
    const int64_t total = counts.sum().item<int64_t>();
    if (total == 0) {
        return labels;
    }
    // If the voxels keep their source order (always so for grids fVDB builds), the labels already
    // follow it. Checking this skips a scatter whose updates mostly land on one entry when a
    // single component holds most voxels.
    const int64_t n = sourceIndex.size(0);
    if (n < 2 || sourceIndex.slice(0, 1).gt(sourceIndex.slice(0, 0, n - 1)).all().item<bool>()) {
        return labels;
    }
    const auto i64            = torch::dtype(torch::kInt64).device(labels.device());
    const int64_t batchSize   = batchHdl.batchSize();
    torch::Tensor voxelCounts = torch::empty({batchSize}, torch::dtype(torch::kInt64));
    auto voxelCountsAcc       = voxelCounts.accessor<int64_t, 1>();
    for (int64_t bi = 0; bi < batchSize; ++bi) {
        voxelCountsAcc[bi] = batchHdl.numVoxelsAt(bi);
    }
    // Offsets that make each grid's labels unique across the batch, spread over its voxels.
    const torch::Tensor labelOffsets = (torch::cumsum(counts, 0) - counts).to(labels.device());
    const torch::Tensor offsets =
        torch::repeat_interleave(labelOffsets, voxelCounts.to(labels.device()), 0, labels.size(0));
    const torch::Tensor ids   = labels + offsets;
    const torch::Tensor first = torch::full({total}, std::numeric_limits<int64_t>::max(), i64)
                                    .scatter_reduce_(0, ids, sourceIndex, "amin");
    // Each grid's source indices follow the previous grid's, so sorting the whole batch's
    // components by first voxel keeps every grid's components within its own label range.
    const torch::Tensor order = torch::argsort(first);
    torch::Tensor rank        = torch::empty_like(order);
    rank.index_put_({order}, torch::arange(total, i64));
    return rank.index({ids}) - offsets;
}

} // namespace

std::tuple<JaggedTensor, torch::Tensor>
connectedComponents(const GridBatchData &batchHdl, const std::optional<JaggedTensor> &mask) {
    // Checked first, so that a grid on an unsupported device is rejected (ValueError) before the
    // mask is validated and pruned.
    TORCH_CHECK_VALUE(batchHdl.device().is_cpu() || batchHdl.device().is_cuda(),
                      "connected_components supports CPU and CUDA grids, got ",
                      batchHdl.device());
    // Neighbour lookups step +1 voxel along each axis on the CPU and +1 leaf origin in NanoVDB's
    // CUDA kernel, and neither steps in the -axis direction. A step past INT32_MAX wraps to
    // INT32_MIN and would join voxels on opposite sides of index space, so grids reaching within a
    // leaf of the top of index space are rejected; the bottom is only ever reached by such a wrap.
    constexpr int32_t kLeafDim  = int32_t(nanovdb::NanoLeaf<nanovdb::ValueOnIndex>::DIM);
    constexpr int32_t kMaxCoord = std::numeric_limits<int32_t>::max() - kLeafDim;
    for (int64_t bi = 0; bi < batchHdl.batchSize(); ++bi) {
        if (batchHdl.numVoxelsAt(bi) == 0) {
            continue;
        }
        const nanovdb::CoordBBox &bbox = batchHdl.bboxAt(bi);
        for (int axis = 0; axis < 3; ++axis) {
            TORCH_CHECK_VALUE(bbox.max()[axis] <= kMaxCoord,
                              "connected_components supports voxel coordinates up to ",
                              kMaxCoord,
                              ", but grid ",
                              bi,
                              " reaches ",
                              bbox.max()[axis],
                              " along axis ",
                              axis);
        }
    }

    if (!mask.has_value()) {
        auto [labels, counts] = FVDB_DISPATCH_KERNEL_DEVICE(
            batchHdl.device(), [&]() { return labelAllVoxels<DeviceTag>(batchHdl); });
        return {batchHdl.jaggedTensor(labels), counts};
    }

    // Label the pruned batch, renumber its labels in the source grid's voxel order, and scatter
    // them back to the voxels they came from; every other voxel gets -1. pruneGrid validates the
    // mask (shape, dtype, device and per-grid split).
    const c10::intrusive_ptr<GridBatchData> pruned = pruneGrid(batchHdl, mask.value());
    auto [prunedLabels, counts]                    = FVDB_DISPATCH_KERNEL_DEVICE(
        pruned->device(), [&]() { return labelAllVoxels<DeviceTag>(*pruned); });

    torch::Tensor labels = torch::full({batchHdl.totalVoxels()},
                                       int64_t(-1),
                                       torch::dtype(torch::kInt64).device(batchHdl.device()));
    if (prunedLabels.numel() > 0) {
        const JaggedTensor ijk = activeGridCoords(*pruned);
        const torch::Tensor index =
            ijkToIndex(batchHdl, ijk, /*cumulative=*/true).jdata().to(torch::kInt64);
        labels.index_copy_(0, index, renumberBySourceIndex(*pruned, prunedLabels, counts, index));
    }
    return {batchHdl.jaggedTensor(labels), counts};
}

} // namespace fvdb::detail::ops
