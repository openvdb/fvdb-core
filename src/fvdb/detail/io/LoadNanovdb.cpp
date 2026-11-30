// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include <fvdb/GridBatchData.h>
#include <fvdb/detail/GridBatchDataFactory.h>
#include <fvdb/detail/io/LoadNanovdb.h>
#include <fvdb/detail/ops/CloneGrid.h>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/nanovdb/GridHeaderUtils.h>

#include <nanovdb/HostBuffer.h>
#include <nanovdb/NanoVDB.h>
#include <nanovdb/io/IO.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/tools/GridBuilder.h>
#include <nanovdb/tools/GridStats.h>
#include <nanovdb/tools/VoxelBlockManager.h>

#include <torch/types.h>

#include <sstream>

namespace fvdb {
namespace detail {
namespace io {

/// @brief Get the gridId^th grid with build type SourceGrid in a grid handle and throw an exception
/// if the grid is none
/// @tparam GridT The build type of the grid to read
/// @param handle The grid handle to read from
/// @param gridId The index of the grid in the handle to read
/// @param bi The batch index of the grid in the handle to read (this is only used for logging)
/// @return A host pointer to the extracted grid
template <typename GridT>
const nanovdb::NanoGrid<GridT> *
getGrid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle, uint32_t gridId, uint32_t bi) {
    const nanovdb::NanoGrid<GridT> *grid = handle.grid<GridT>(gridId);
    char gridTypeStr[nanovdb::strlen<nanovdb::GridType>()];
    nanovdb::toStr(gridTypeStr, handle.gridType(gridId));
    char expectedGridTypeStr[nanovdb::strlen<nanovdb::GridType>()];
    nanovdb::toStr(expectedGridTypeStr, nanovdb::toGridType<GridT>());
    TORCH_CHECK(gridId < handle.gridCount(),
                "Failed to load grid " + std::to_string(gridId) + " from handle at batch index " +
                    std::to_string(bi) + std::string(". Grid index out of bounds."));
    TORCH_CHECK(grid != nullptr,
                "Failed to load grid " + std::to_string(gridId) + " from handle at batch index " +
                    std::to_string(bi) + std::string(". Grid has type ") + gridTypeStr +
                    std::string(", but expected ") + expectedGridTypeStr + ".");
    return grid;
}

/// @brief Set the (row) value at index rowIdx of a tensor with 2 dimensions.
///        Specialized to accept useful nanovdb types (e.g. Vec3f, Vec4f, etc...)
/// @tparam TensorAccessorT The type of tensor accessor to use (e.g. torch::TensorAccessor,
/// torch::PackedTensorAccessor)
/// @tparam ValueT The input type of the row to write to the tensor (e.g. float, nanovdb::Vec3f,
/// nanovdb::Vec4f)
/// @param acc The accessor to the tensor (must refer to a 2D tensor)
/// @param rowIdx The row to read from
/// @return The rowIdx^th row of the tensor casted to ValueT
template <typename TensorAccessorT, class ValueT>
inline void
valueSetter(TensorAccessorT &acc, int idx, const ValueT &value) {
    acc[idx][0] = value;
}
template <class TensorAccessorT>
inline void
valueSetter(TensorAccessorT &acc, int idx, const nanovdb::Vec3f &value) {
    acc[idx][0] = value[0];
    acc[idx][1] = value[1];
    acc[idx][2] = value[2];
}
template <class TensorAccessorT>
inline void
valueSetter(TensorAccessorT &acc, int idx, const nanovdb::Vec3d &value) {
    acc[idx][0] = value[0];
    acc[idx][1] = value[1];
    acc[idx][2] = value[2];
}
template <class TensorAccessorT>
inline void
valueSetter(TensorAccessorT &acc, int idx, const nanovdb::Vec4f &value) {
    acc[idx][0] = value[0];
    acc[idx][1] = value[1];
    acc[idx][2] = value[2];
    acc[idx][3] = value[3];
}
template <class TensorAccessorT>
inline void
valueSetter(TensorAccessorT &acc, int idx, const nanovdb::Vec4d &value) {
    acc[idx][0] = value[0];
    acc[idx][1] = value[1];
    acc[idx][2] = value[2];
    acc[idx][3] = value[3];
}
template <class TensorAccessorT>
inline void
valueSetter(TensorAccessorT &acc, int idx, const nanovdb::math::Rgba8 &value) {
    acc[idx][0] = value.r();
    acc[idx][1] = value.g();
    acc[idx][2] = value.b();
    acc[idx][3] = value.a();
}

/// @brief Return whether a nanovdb blind metadata is a valid FVDB tensor grid blind metadata,
///        and if so, what the dtype is (if any).
///        FVDB Blind data is named "fvdb_jdata<dtype>" where dtype is an optional dtype name. If no
///        dtype is specified, then the blind data just records the  size of the tensor, and the
///        scalar type should be determinied from the grid type itself (e.g. Vec3f grids will have a
///        float32 scalar type).
/// @param blindMetadata The blind metadata to check
/// @return A tuple containing whether the blind metadata is valid, and the dtype of the tensor (or
/// None if no dtype is specified)
std::tuple<bool, std::optional<torch::Dtype>>
isFvdbBlindData(const nanovdb::GridBlindMetaData &blindMetadata) {
    if (strncmp(blindMetadata.mName, "fvdb_jdata", 10) != 0) {
        return std::make_tuple(false, std::nullopt);
    }

    // Check if we load the dtype name, we won't overrun the buffer
    const int64_t blindDataNameLen =
        strnlen(blindMetadata.mName, nanovdb::GridBlindMetaData::MaxNameSize);
    TORCH_CHECK(blindDataNameLen < nanovdb::GridBlindMetaData::MaxNameSize,
                "Invalid blind metadata for nanovdb grid.");

    // There's no scalar type specified -- we're just storing a size of the tensor
    if (blindDataNameLen == 10) {
        return std::make_tuple(true, std::nullopt);
    }

    // Get the dtype of the blind data tensor
    const std::string blindDtypeName = std::string(blindMetadata.mName + 10);
    const torch::Dtype blindDtype    = c10::getStringToDtypeMap().at(blindDtypeName);
    return std::make_tuple(true, std::optional<torch::Dtype>(blindDtype));
}

/// @brief Copy a source index grid (ValueIndex or ValueOnIndex) to a
/// nanovdb::GridHandle<nanovdb::HostBuffer>.
///        If the source type is ValueIndex it will be set to ValueOnIndex. A grid saved without
///        bounding boxes (StatsMode::Disable) gets them computed, so every grid in fVDB has valid
///        node bounding boxes.
/// @tparam SourceGridT The type of the source grid (must be a nanovdb::ValueIndex)
/// @tparam TargetGridT The type of the target grid (must be a form of index grid)
/// @param sourceGrid A host pointer to the source grid to copy
/// @return A handle to the copied grid
template <typename SourceGridT, typename TargetGridT>
nanovdb::GridHandle<nanovdb::HostBuffer>
copyIndexGridToHandle(const nanovdb::NanoGrid<SourceGridT> *sourceGrid) {
    constexpr bool isSrcValueOnIndex =
        nanovdb::util::is_same<SourceGridT, nanovdb::ValueOnIndex>::value;
    constexpr bool isSrcValueIndex =
        nanovdb::util::is_same<SourceGridT, nanovdb::ValueIndex>::value;
    constexpr bool isTgtValueOnIndex =
        nanovdb::util::is_same<TargetGridT, nanovdb::ValueOnIndex>::value;

    static_assert(isSrcValueOnIndex || isSrcValueIndex,
                  "Bad source type in copyIndexGridToHandle must be an Index grid type.");
    static_assert(isTgtValueOnIndex,
                  "Bad target type in copyIndexGridToHandle must be ValueOnIndex.");

    const ptrdiff_t gridSize =
        sourceGrid->blindDataCount() > 0
            ? nanovdb::util::PtrDiff(&sourceGrid->blindMetaData(0), sourceGrid)
            : sourceGrid->gridSize();
    nanovdb::HostBuffer buf(gridSize);
    memcpy(buf.data(), sourceGrid, gridSize);
    nanovdb::GridData *data = reinterpret_cast<nanovdb::GridData *>(buf.data());
    // Copied out of a multi-grid file, without its blind data: make the header describe exactly
    // this buffer (grid 0 of 1, this size, no blind data, checksum disabled). GridHandle validates
    // that at construction.
    normalizeStandaloneGridHeader(data, gridSize);
    data->mGridClass = nanovdb::GridClass::IndexGrid;
    data->mGridType  = nanovdb::toGridType<TargetGridT>();
    nanovdb::GridHandle<nanovdb::HostBuffer> handle(std::move(buf));
    // A grid saved with StatsMode::Disable keeps each node's origin but leaves the rest of its
    // bbox unset, and fVDB reads the node, root and grid bboxes (e.g. to size and place topology
    // passes, and for bbox queries). Without active voxels a grid has no bbox either way, and
    // recomputing it is a no-op.
    nanovdb::NanoGrid<TargetGridT> *grid = handle.template grid<TargetGridT>();
    if (!grid->hasBBox()) {
        nanovdb::tools::updateGridStats(grid, nanovdb::tools::StatsMode::BBox);
    }
    return handle;
}

/// @brief Whether a copied index grid meets the layout fVDB's CUDA ops need to iterate its active
///        voxels through the VoxelBlockManager (see nanovdb/tools/VoxelBlockManager.h): no leaf
///        without active voxels, no active tiles, and leaf value indices running 1..N in leaf
///        order. fVDB's own grids always meet it.
inline bool
isVoxelBlockManagerCompatible(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle) {
    return nanovdb::tools::isVoxelBlockManagerCompatible(handle.grid<nanovdb::ValueOnIndex>());
}

/// @brief Rebuild a copied index grid that does not meet the VoxelBlockManager layout. Index gaps,
///        from indexed stats or tiles or from a ValueIndex grid relabelled ValueOnIndex, go away
///        when the grid is rebuilt from its source; the grid carries no data, so nothing is lost.
///        Leaves without active voxels and active tiles survive the rebuild
///        (AcademySoftwareFoundation/openvdb#2436), so such grids are rejected.
template <typename SourceGridT>
nanovdb::GridHandle<nanovdb::HostBuffer>
makeVoxelBlockManagerCompatible(nanovdb::GridHandle<nanovdb::HostBuffer> handle,
                                const nanovdb::NanoGrid<SourceGridT> *sourceGrid) {
    if (isVoxelBlockManagerCompatible(handle)) {
        return handle;
    }
    auto rebuilt =
        nanovdb::tools::createNanoGrid<nanovdb::NanoGrid<SourceGridT>,
                                       nanovdb::ValueOnIndex,
                                       nanovdb::HostBuffer>(*sourceGrid, 0u, false, false);
    TORCH_CHECK_VALUE(isVoxelBlockManagerCompatible(rebuilt),
                      "Index grid '",
                      sourceGrid->gridName(),
                      "' has leaves with no active voxels or has active tiles, which fVDB cannot "
                      "load. Prune its inactive leaves and tiles before saving it.");
    reinterpret_cast<nanovdb::GridData *>(rebuilt.data())->mGridClass =
        nanovdb::GridClass::IndexGrid;
    return rebuilt;
}

/// @brief Load a nanovdb ValueOnIndex grid with tensor blind metatada (GridClass = TensorGrid) into
///        an index grid of the same type stored in a HostBuffer) and a torch tensor of data
///        (i.e. the standard grid format for FVDB).
/// @tparam SourceGridT The type of the source grid (must be a nanovdb::ValueOnIndex)
/// @tparam TargetGridT The type of the target grid (must be a form of index grid)
/// @param sourceGrid A host pointer to the source grid to load
/// @return A tuple containing the index grid, the name of the grid, the tensor of data, the voxel
/// size, and the voxel origin
template <class SourceGridT, class TargetGridT>
std::tuple<nanovdb::GridHandle<nanovdb::HostBuffer>,
           std::string,
           torch::Tensor,
           nanovdb::Vec3d,
           nanovdb::Vec3d>
nanovdbTensorGridToFVDBGrid(const nanovdb::NanoGrid<SourceGridT> *sourceGrid) {
    static_assert(nanovdb::util::is_same<SourceGridT, nanovdb::ValueOnIndex>::value,
                  "Bad source grid type in nanovdbTensorGridToFVDBGrid. Must be ValueOnIndex.");
    static_assert(nanovdb::util::is_same<TargetGridT, nanovdb::ValueOnIndex>::value,
                  "Bad target grid type in nanovdbTensorGridToFVDBGrid. Must be ValueOnIndex.");
    static_assert(
        nanovdb::util::is_same<SourceGridT, TargetGridT>::value,
        "Mismatched source and target grid types in nanovdbTensorGridToFVDBGrid. They must be identical.");

    TORCH_CHECK(
        sourceGrid->gridClass() == nanovdb::GridClass::TensorGrid,
        "Invalid grid class: Index grids which are not saved with fVDB are not yet supported.");

    // Copy the index grid from the loaded buffer and update metadata to be consisten with FVDB
    nanovdb::GridHandle<nanovdb::HostBuffer> retHandle =
        copyIndexGridToHandle<SourceGridT, TargetGridT>(sourceGrid);
    // The data rows follow the grid's value indices, so the grid cannot be rebuilt here
    TORCH_CHECK_VALUE(isVoxelBlockManagerCompatible(retHandle),
                      "Tensor grid '",
                      sourceGrid->gridName(),
                      "' has leaves with no active voxels, active tiles, or gaps in its value "
                      "indices, which fVDB cannot load.");

    // Check if this grid has FVDB blind data attached to it
    bool foundFVDB          = false;
    unsigned fvdbBlindIndex = 0;
    torch::Dtype blindDtype;
    for (unsigned i = 0; i < sourceGrid->blindDataCount(); i += 1) {
        const nanovdb::GridBlindMetaData &blindMetadata = sourceGrid->blindMetaData(i);
        // Don't need to warn for grid name
        if (blindMetadata.mDataClass == nanovdb::GridBlindDataClass::GridName) {
            continue;
        }
        std::tuple<bool, std::optional<torch::Dtype>> isFvdb = isFvdbBlindData(blindMetadata);
        if (std::get<0>(isFvdb)) {
            TORCH_CHECK(
                !foundFVDB,
                "Internal Error: Grid has multiple FVDB blind data tensors. Only one is supported.");
            TORCH_CHECK(std::get<1>(isFvdb).has_value(),
                        "Invalid blind metadata for nanovdb Tensor grid.");
            foundFVDB      = true;
            fvdbBlindIndex = i;
            blindDtype     = std::get<1>(isFvdb).value();
        } else {
            TORCH_WARN(
                "Grid has blind data, but it is not valid FVDB blind data. Blind data will be ignored.");
        }
    }

    // If there is no FVDB blind data, this is just an index grid, so just return an empty data
    // tensor
    if (!foundFVDB) {
        return std::make_tuple(std::move(retHandle),
                               sourceGrid->gridName(),
                               torch::empty({0}),
                               sourceGrid->data()->mVoxelSize,
                               sourceGrid->data()->mMap.applyMap(nanovdb::Vec3d(0.0)));
    }

    // Pointer to actual blind data
    uint8_t *readHead = (uint8_t *)(sourceGrid->blindMetaData(fvdbBlindIndex).blindData());

    // Read the shape of the tensor
    const int64_t ndim = *reinterpret_cast<int64_t *>(readHead);
    readHead += sizeof(int64_t);
    std::vector<int64_t> blindDataShape;
    blindDataShape.reserve(ndim);
    for (int i = 0; i < ndim; i++) {
        blindDataShape.push_back(*reinterpret_cast<int64_t *>(readHead));
        readHead += sizeof(int64_t);
    }

    // Copy the blind data tensor
    torch::Tensor retData =
        torch::from_blob(const_cast<uint8_t *>(readHead), blindDataShape, blindDtype).clone();

    // Load the name and the transform
    const std::string name         = sourceGrid->gridName();
    const nanovdb::Vec3d voxSize   = sourceGrid->mVoxelSize;
    const nanovdb::Vec3d voxOrigin = sourceGrid->mMap.applyMap(nanovdb::Vec3d(0.0));
    return std::make_tuple(std::move(retHandle), name, retData, voxSize, voxOrigin);
}

/// @brief Load a nanovdb index grid (ValueOnIndex or ValueIndex) into an ValueOnIndex or
///        ValueIndex grid (stored in a HostBuffer) and an empty tensor of data (i.e. the
///        standard grid format for FVDB).
/// @tparam SourceGridT The type of the source grid (must not be an index grid)
/// @tparam TargetGridT The type of the target grid (must be a nanovdb::ValueOnIndex)
/// @param sourceGrid A host pointer to the source grid to load
/// @return A tuple containing the index grid, the name of the grid, the empty tensor of data, the
/// voxel size, and the voxel origin
template <class SourceGridT, class TargetGridT>
std::tuple<nanovdb::GridHandle<nanovdb::HostBuffer>,
           std::string,
           torch::Tensor,
           nanovdb::Vec3d,
           nanovdb::Vec3d>
nanovdbIndexGridToFVDBGrid(const nanovdb::NanoGrid<SourceGridT> *sourceGrid) {
    nanovdb::GridHandle<nanovdb::HostBuffer> retHandle = makeVoxelBlockManagerCompatible(
        copyIndexGridToHandle<SourceGridT, TargetGridT>(sourceGrid), sourceGrid);
    const std::string name         = sourceGrid->gridName();
    const nanovdb::Vec3d voxSize   = sourceGrid->data()->mVoxelSize;
    const nanovdb::Vec3d voxOrigin = sourceGrid->data()->mMap.applyMap(nanovdb::Vec3d(0.0));
    return std::make_tuple(std::move(retHandle), name, torch::empty({0}), voxSize, voxOrigin);
}

/// @brief Load a nanovdb grid with scalar or vector data stored in the leaves into a ValueOnIndex
/// grid
///        (stored in a HostBuffer) and a tensor of data (i.e. the standard grid format for
///        FVDB).
/// @tparam SourceGridT The type of the source grid (must not be an index grid)
/// @tparam TargetGridT The type of the target grid (must be a nanovdb::ValueOnIndex)
/// @tparam ScalarType The scalar type of data stored in the source grid
/// @tparam DataDim The dimension of the data stored in the source grid
/// @param sourceGrid A host pointer to the source grid to load
/// @return A tuple containing the index grid, the name of the grid, the tensor of data, the voxel
/// size, and the voxel origin
template <class SourceGridT, class ScalarType, class TargetGridT, int DataDim>
std::tuple<nanovdb::GridHandle<nanovdb::HostBuffer>,
           std::string,
           torch::Tensor,
           nanovdb::Vec3d,
           nanovdb::Vec3d>
nanovdbGridToFvdbGrid(const nanovdb::NanoGrid<SourceGridT> *sourceGrid) {
    static_assert(nanovdb::util::is_same<TargetGridT, nanovdb::ValueOnIndex>::value,
                  "Bad target type in copyIndexGridToHandle must be ValueOnIndex.");

    static_assert(
        !nanovdb::util::is_same<SourceGridT, nanovdb::ValueOnIndex>::value &&
            !nanovdb::util::is_same<SourceGridT, nanovdb::ValueIndex>::value,
        "Bad source type in nanovdbGridToIndexGridAndData must NOT be an Index grid type.");

    // Create the index grid for the loaded grid
    using ProxyGridT       = nanovdb::tools::build::Grid<float>;
    auto proxyGrid         = std::make_shared<ProxyGridT>(0.0f);
    auto proxyGridAccessor = proxyGrid->getWriteAccessor();
    for (auto it = ActiveVoxelIteratorIJKOnly<SourceGridT>(sourceGrid->tree()); it.isValid();
         it++) {
        proxyGridAccessor.setValue(*it, 1.0f);
    }
    proxyGridAccessor.merge();
    nanovdb::GridHandle<nanovdb::HostBuffer> retHandle =
        nanovdb::tools::createNanoGrid<ProxyGridT, TargetGridT, nanovdb::HostBuffer>(
            *proxyGrid, 0u, false, false);
    nanovdb::NanoGrid<TargetGridT> *outGrid = retHandle.template grid<TargetGridT>();
    TORCH_CHECK(outGrid != nullptr, "Internal error: failed to get outGrid.");
    TORCH_CHECK(outGrid->gridClass() == nanovdb::GridClass::IndexGrid,
                "Internal error: outGrid is not an index grid.");
    TORCH_CHECK(outGrid->gridType() == nanovdb::GridType::OnIndex,
                "Internal error: outGrid is not an index grid.");

    // Load data at the voxels into a tensor
    int64_t numVox            = outGrid->activeVoxelCount();
    int64_t dim               = DataDim;
    torch::TensorOptions opts = torch::TensorOptions().device(torch::kCPU).dtype<ScalarType>();
    torch::Tensor outData     = torch::empty({numVox, dim}, opts);
    auto outDataAcc           = outData.accessor<ScalarType, 2>();
    auto sourceGridAccessor   = sourceGrid->getAccessor();
    for (auto it = ActiveVoxelIterator<-1>(outGrid->tree()); it.isValid(); it++) {
        valueSetter(outDataAcc, it->second, sourceGridAccessor.getValue(it->first));
    }

    // If there's extra blind data we need to load, check if any of it is FVDB blind data.
    // We use FVDB blind data in save to store the shape of the tensor so we can load it back in the
    // same shape the user saved it in. This lets us handle saving (N, 1), (1, N, 1), (N, )...
    // shaped tensors properly.
    bool foundFVDB = false;
    for (unsigned i = 0; i < sourceGrid->blindDataCount(); i += 1) {
        const nanovdb::GridBlindMetaData &blindMetadata = sourceGrid->blindMetaData(i);

        // Don't need to warn for grid name
        if (blindMetadata.mDataClass == nanovdb::GridBlindDataClass::GridName) {
            continue;
        }

        // Otherwise, check if this is an FVDB blind data tensor
        std::tuple<bool, std::optional<torch::Dtype>> isFvdb = isFvdbBlindData(blindMetadata);
        if (!std::get<0>(isFvdb)) {
            TORCH_WARN(
                "Grid has blind data, but it is not valid FVDB blind data. Blind data will be ignored.");
        } else {
            TORCH_CHECK(
                !foundFVDB,
                "Internal Error: Grid has multiple FVDB blind data tensors. Only one is supported.");
            foundFVDB = true;
            TORCH_CHECK(
                !std::get<1>(isFvdb).has_value(),
                "Invalid FVDB blind metadata for nanovdb grid. Should not have extra type.");

            // Pointer to actual blind data
            uint8_t *readHead = (uint8_t *)(blindMetadata.blindData());

            // Read the shape of the tensor
            const int64_t ndim = *reinterpret_cast<int64_t *>(readHead);
            TORCH_CHECK(blindMetadata.blindDataSize() ==
                            nanovdb::math::AlignUp<32U>(sizeof(int64_t) * (ndim + 1)),
                        "Invalid FVDB blind data for nanovdb grid. Unexpected size.");
            readHead += sizeof(int64_t);
            std::vector<int64_t> blindDataShape;
            blindDataShape.reserve(ndim);
            for (int i = 0; i < ndim; i++) {
                blindDataShape.push_back(*reinterpret_cast<int64_t *>(readHead));
                readHead += sizeof(int64_t);
            }

            outData = outData.reshape(blindDataShape);
        }
    }

    // Load the name and the transform
    const std::string name         = sourceGrid->gridName();
    const nanovdb::Vec3d voxSize   = sourceGrid->data()->mVoxelSize;
    const nanovdb::Vec3d voxOrigin = sourceGrid->data()->mMap.applyMap(nanovdb::Vec3d(0.0));

    return std::make_tuple(std::move(retHandle), name, outData, voxSize, voxOrigin);
}

/// @brief Load a single nanovdb grid in a nanovdb::GridHandle<nanovdb::HostBuffer> into an
/// ValueOnIndex grid
///        stored in a nanovdb::GridHandle<nanovdb::HostBuffer> as well as torch::Tensor encoding
///        the data at the voxels (i.e. the standard format for FVDB). There are 3 cases:
///          1. The input grid has scalar or vector values at the leaves:
///            - Load a ValueOnIndex grid and torch::Tensor of values
///          2. The input grid is a ValueOnIndex and has its grid class set to
///          TensorGrid:
///            - Load a matching ValueOnIndex grid and torch::Tensor of values
///            corresponding to
///              the blind data (if it is present)
///          3. The input grid is an index grid (ValueIndex or ValueOnIndex) but doesn't
///          have a TensorGrid class set:
///            - Load a ValueOnIndex grid and an empty torch::Tensor of values and an empty
///               torch::Tensor of values
///
///
/// @param handle The grid handle to read from
/// @param gridId The index of the grid in the handle to read
/// @param bi The batch index of the grid in the handle to read (this is only used for logging)
/// @return A tuple containing the loaded index grid, the name of the grid, the tensor of data, the
/// voxel size, and the voxel origin
std::tuple<nanovdb::GridHandle<nanovdb::HostBuffer>,
           std::string,
           torch::Tensor,
           nanovdb::Vec3d,
           nanovdb::Vec3d>
loadOneGrid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle, uint32_t gridId, uint32_t bi) {
    // A single nanovdb::GridHandle can contain multiple grids of different types
    if (handle.gridMetaData(gridId)->gridClass() == nanovdb::GridClass::TensorGrid) {
        TORCH_CHECK(
            handle.gridType(gridId) == nanovdb::GridType::OnIndex,
            "Invalid grid type: Tensor grids which are not saved with fVDB are not yet supported.");
        const nanovdb::NanoGrid<nanovdb::ValueOnIndex> *sourceGrid =
            getGrid<nanovdb::ValueOnIndex>(handle, gridId, bi);
        return nanovdbTensorGridToFVDBGrid<nanovdb::ValueOnIndex, nanovdb::ValueOnIndex>(
            sourceGrid);
    }

    switch (handle.gridType(gridId)) {
    case nanovdb::GridType::Float: {
        const nanovdb::NanoGrid<float> *sourceGrid = getGrid<float>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<float, float, nanovdb::ValueOnIndex, 1>(sourceGrid);
    }
    case nanovdb::GridType::Double: {
        const nanovdb::NanoGrid<double> *sourceGrid = getGrid<double>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<double, double, nanovdb::ValueOnIndex, 1>(sourceGrid);
    }
    case nanovdb::GridType::Int32: {
        const nanovdb::NanoGrid<int32_t> *sourceGrid = getGrid<int32_t>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<int32_t, int32_t, nanovdb::ValueOnIndex, 1>(sourceGrid);
    }
    case nanovdb::GridType::Int64: {
        const nanovdb::NanoGrid<int64_t> *sourceGrid = getGrid<int64_t>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<int64_t, int64_t, nanovdb::ValueOnIndex, 1>(sourceGrid);
    }
    case nanovdb::GridType::Mask:
    case nanovdb::GridType::Boolean: {
        const nanovdb::NanoGrid<nanovdb::ValueMask> *sourceGrid =
            getGrid<nanovdb::ValueMask>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::ValueMask, bool, nanovdb::ValueOnIndex, 1>(
            sourceGrid);
    }
    case nanovdb::GridType::Vec3f: {
        const nanovdb::NanoGrid<nanovdb::Vec3f> *sourceGrid =
            getGrid<nanovdb::Vec3f>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::Vec3f, float, nanovdb::ValueOnIndex, 3>(sourceGrid);
    }
    case nanovdb::GridType::Vec3d: {
        const nanovdb::NanoGrid<nanovdb::Vec3d> *sourceGrid =
            getGrid<nanovdb::Vec3d>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::Vec3d, double, nanovdb::ValueOnIndex, 3>(sourceGrid);
    }
    case nanovdb::GridType::RGBA8: {
        const nanovdb::NanoGrid<nanovdb::math::Rgba8> *sourceGrid =
            getGrid<nanovdb::math::Rgba8>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::math::Rgba8, uint8_t, nanovdb::ValueOnIndex, 4>(
            sourceGrid);
    }
    case nanovdb::GridType::Vec4f: {
        const nanovdb::NanoGrid<nanovdb::Vec4f> *sourceGrid =
            getGrid<nanovdb::Vec4f>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::Vec4f, float, nanovdb::ValueOnIndex, 4>(sourceGrid);
    }
    case nanovdb::GridType::Vec4d: {
        const nanovdb::NanoGrid<nanovdb::Vec4d> *sourceGrid =
            getGrid<nanovdb::Vec4d>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::Vec4d, double, nanovdb::ValueOnIndex, 4>(sourceGrid);
    }
    case nanovdb::GridType::Fp16: {
        const nanovdb::NanoGrid<nanovdb::Fp16> *sourceGrid =
            getGrid<nanovdb::Fp16>(handle, gridId, bi);
        return nanovdbGridToFvdbGrid<nanovdb::Fp16, torch::Half, nanovdb::ValueOnIndex, 1>(
            sourceGrid);
    }
    case nanovdb::GridType::Index: {
        const nanovdb::NanoGrid<nanovdb::ValueIndex> *sourceGrid =
            getGrid<nanovdb::ValueIndex>(handle, gridId, bi);
        return nanovdbIndexGridToFVDBGrid<nanovdb::ValueIndex, nanovdb::ValueOnIndex>(sourceGrid);
    }
    case nanovdb::GridType::OnIndex: {
        const nanovdb::NanoGrid<nanovdb::ValueOnIndex> *sourceGrid =
            getGrid<nanovdb::ValueOnIndex>(handle, gridId, bi);
        return nanovdbIndexGridToFVDBGrid<nanovdb::ValueOnIndex, nanovdb::ValueOnIndex>(sourceGrid);
    }
    default:
        // Unhandled cases include: Int16, UInt32, Fp4, Fp8, FpN
        char gridTypeStr[nanovdb::strlen<nanovdb::GridType>()];
        nanovdb::toStr(gridTypeStr, handle.gridType(gridId));
        throw std::runtime_error(std::string("Grid type not supported: ") + gridTypeStr);
    }
}

namespace {

/// @brief Format a tensor's shape and dtype as a human readable string, e.g. "[N, 3] (float32)".
std::string
formatShapeAndDtype(const torch::Tensor &t) {
    std::ostringstream oss;
    oss << "[";
    for (int64_t d = 0; d < t.dim(); ++d) {
        if (d > 0)
            oss << ", ";
        oss << t.size(d);
    }
    oss << "] (" << c10::toString(t.scalar_type()) << ")";
    return oss.str();
}

/// @brief JaggedTensor packs the per-grid data tensors along dim 0 into a single backing tensor
/// (see JaggedTensor::JaggedTensor(const std::vector<torch::Tensor>&)). That concat requires every
/// tensor to share dtype and all sizes beyond dim 0. Grids saved with different value types
/// (e.g. a Float grid at [N, 1] float32 next to a Vec3f grid at [M, 3] float32) cannot be packed
/// together. Throw an error with the specific offending grids and a workaround.
void
validateTrailingShapeAndDtype(const std::vector<torch::Tensor> &data,
                              const std::vector<std::string> &names) {
    if (data.size() <= 1) {
        return;
    }
    const torch::Tensor &ref = data.front();
    const auto nameAt        = [&](size_t i) -> std::string {
        return i < names.size() ? names[i] : std::string("");
    };
    for (size_t i = 1; i < data.size(); ++i) {
        const torch::Tensor &t = data[i];
        bool shapeOk           = t.dim() == ref.dim();
        if (shapeOk) {
            for (int64_t d = 1; d < ref.dim(); ++d) {
                if (t.size(d) != ref.size(d)) {
                    shapeOk = false;
                    break;
                }
            }
        }
        const bool dtypeOk = t.dtype() == ref.dtype();
        if (!shapeOk || !dtypeOk) {
            // Identify the specific kind(s) of mismatch so the lead-in matches the
            // detailed shape/dtype diff printed below. We always keep the phrase
            // "mixed value type" because it is the conceptual umbrella used in the
            // public docs and is asserted by tests/unit/test_io.py.
            std::string mismatch;
            if (!dtypeOk && !shapeOk) {
                mismatch = "dtype and trailing shape";
            } else if (!dtypeOk) {
                mismatch = "dtype";
            } else if (t.dim() != ref.dim()) {
                mismatch = "rank";
            } else {
                mismatch = "trailing shape";
            }
            TORCH_CHECK_VALUE(
                false,
                "Cannot load grids of mixed value type (mismatched ",
                mismatch,
                ") into a single GridBatch/JaggedTensor. Per-grid data tensors must share ",
                "dtype, rank, and all sizes beyond dim 0. Grid 0 (\"",
                nameAt(0),
                "\") has data ",
                formatShapeAndDtype(ref),
                " while grid ",
                i,
                " (\"",
                nameAt(i),
                "\") has data ",
                formatShapeAndDtype(t),
                ". Load such grids one at a time using name or index selectors, or select ",
                "a subset of grids that share the same dtype and trailing shape.");
        }
    }
}

} // namespace

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, std::vector<std::string>>
fromNVDB(nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
         const std::optional<torch::Device> maybeDevice) {
    // Load the grids, data, names, voxel origins, and sizes
    std::vector<torch::Tensor> data;
    std::vector<nanovdb::GridHandle<nanovdb::HostBuffer>> grids;
    std::vector<nanovdb::Vec3d> voxSizes, voxOrigins;
    std::vector<std::string> names;
    uint32_t bi = 0;
    for (size_t gridId = 0; gridId < handle.gridCount(); gridId += 1) {
        auto gridData = loadOneGrid(handle, gridId, bi);
        grids.push_back(std::move(std::get<0>(gridData)));
        names.push_back(std::move(std::get<1>(gridData)));
        data.push_back(std::move(std::get<2>(gridData)));
        voxSizes.push_back(std::move(std::get<3>(gridData)));
        voxOrigins.push_back(std::move(std::get<4>(gridData)));

        bi += 1;
    }

    validateTrailingShapeAndDtype(data, names);

    // Merge all the loaded grids into a single handle
    TORCH_CHECK_VALUE(grids.size() <= static_cast<size_t>(GridBatchData::MAX_GRIDS_PER_BATCH),
                      "Cannot load more than ",
                      GridBatchData::MAX_GRIDS_PER_BATCH,
                      " grids.");
    GridStorage resCpu(nanovdb::mergeGrids(grids));
    auto ret = makeGridBatchData(std::move(resCpu), voxSizes, voxOrigins);

    // Merge loaded data Tensors into a JaggedTensor
    JaggedTensor dataJagged(data);

    // Transfer the grid handle to the device the user requested
    if (maybeDevice.has_value()) {
        torch::Device toDevice = maybeDevice.value();
        if (toDevice != ret->device()) {
            ret        = ops::cloneGrid(*ret, toDevice);
            dataJagged = dataJagged.to(toDevice);
        }
    }

    return std::make_tuple(ret, dataJagged, names);
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, std::vector<std::string>>
fromNVDB(const std::vector<nanovdb::GridHandle<nanovdb::HostBuffer>> &handles,
         const std::optional<torch::Device> maybeDevice) {
    // Load the grids, data, names, voxel origins, and sizes
    std::vector<torch::Tensor> data;
    std::vector<nanovdb::GridHandle<nanovdb::HostBuffer>> grids;
    std::vector<nanovdb::Vec3d> voxSizes, voxOrigins;
    std::vector<std::string> names;
    uint32_t bi = 0;
    for (const auto &handle: handles) {
        for (size_t gridId = 0; gridId < handle.gridCount(); gridId += 1) {
            auto gridData = loadOneGrid(handle, gridId, bi);
            grids.push_back(std::move(std::get<0>(gridData)));
            names.push_back(std::move(std::get<1>(gridData)));
            data.push_back(std::move(std::get<2>(gridData)));
            voxSizes.push_back(std::move(std::get<3>(gridData)));
            voxOrigins.push_back(std::move(std::get<4>(gridData)));

            bi += 1;
        }
    }

    validateTrailingShapeAndDtype(data, names);

    // Merge all the loaded grids into a single handle
    TORCH_CHECK_VALUE(grids.size() <= static_cast<size_t>(GridBatchData::MAX_GRIDS_PER_BATCH),
                      "Cannot load more than ",
                      GridBatchData::MAX_GRIDS_PER_BATCH,
                      " grids.");
    GridStorage resCpu(nanovdb::mergeGrids(grids));
    auto ret = makeGridBatchData(std::move(resCpu), voxSizes, voxOrigins);

    // Merge loaded data Tensors into a JaggedTensor
    JaggedTensor dataJagged(data);

    // Transfer the grid handle to the device the user requested
    if (maybeDevice.has_value()) {
        torch::Device toDevice = maybeDevice.value();
        if (toDevice != ret->device()) {
            ret        = ops::cloneGrid(*ret, toDevice);
            dataJagged = dataJagged.to(toDevice);
        }
    }

    return std::make_tuple(ret, dataJagged, names);
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, std::vector<std::string>>
loadNVDB(const std::string &path,
         const std::vector<uint64_t> &indices,
         const torch::Device &device,
         bool verbose) {
    std::vector<nanovdb::GridHandle<nanovdb::HostBuffer>> sourceHandles;
    for (uint64_t index: indices) {
        try {
            sourceHandles.emplace_back(
                nanovdb::io::readGrid<nanovdb::HostBuffer>(path, index, verbose));
        } catch (std::runtime_error &e) {
            TORCH_CHECK_INDEX(false, "Grid id ", index, " is out of range.");
        }
    }
    return fromNVDB(sourceHandles, device);
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, std::vector<std::string>>
loadNVDB(const std::string &path,
         const std::vector<std::string> &names,
         const torch::Device &device,
         bool verbose) {
    std::vector<nanovdb::GridHandle<nanovdb::HostBuffer>> sourceHandles;
    for (const std::string &name: names) {
        try {
            sourceHandles.emplace_back(
                nanovdb::io::readGrid<nanovdb::HostBuffer>(path, name, verbose));
        } catch (std::runtime_error &e) {
            TORCH_CHECK_INDEX(false, "Grid with name '", name, "' not found in file '", path, "'.");
        }
    }
    return fromNVDB(sourceHandles, device);
}

std::tuple<c10::intrusive_ptr<GridBatchData>, JaggedTensor, std::vector<std::string>>
loadNVDB(const std::string &path, const torch::Device &device, bool verbose) {
    auto sourceHandles = nanovdb::io::readGrids<nanovdb::HostBuffer, std::vector>(path, verbose);
    return fromNVDB(sourceHandles, device);
}

std::vector<NanoVDBGridMetadata>
readNVDBMetaData(const std::string &path) {
    std::vector<nanovdb::io::FileGridMetaData> fileMeta;
    try {
        fileMeta = nanovdb::io::readGridMetaData(path);
    } catch (const std::exception &e) {
        TORCH_CHECK(false, "Failed to read nanovdb metadata from '", path, "': ", e.what());
    }

    std::vector<NanoVDBGridMetadata> out;
    out.reserve(fileMeta.size());
    for (const auto &m: fileMeta) {
        NanoVDBGridMetadata info;
        info.name = m.gridName;

        char typeStr[nanovdb::strlen<nanovdb::GridType>()];
        nanovdb::toStr(typeStr, m.gridType);
        info.type = typeStr;

        char classStr[nanovdb::strlen<nanovdb::GridClass>()];
        nanovdb::toStr(classStr, m.gridClass);
        info.gridClass = classStr;

        info.voxelCount = static_cast<int64_t>(m.voxelCount);

        info.voxelSize    = m.voxelSize;
        info.indexBBoxMin = m.indexBBox.min();
        info.indexBBoxMax = m.indexBBox.max();

        out.push_back(std::move(info));
    }
    return out;
}

} // namespace io
} // namespace detail
} // namespace fvdb
