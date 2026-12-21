// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include <fvdb/detail/VbmCache.h>
#include <fvdb/detail/ops/MarchingCubes.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/ForEachCPU.h>
#include <fvdb/detail/utils/MarchingCubesData.h>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/cuda/ForEachCUDA.cuh>
#include <fvdb/detail/utils/cuda/GridDim.h>

#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>

#include <ATen/Dispatch_v2.h>
#include <ATen/cuda/Atomic.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <c10/util/Half.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace fvdb {
namespace detail {
namespace ops {

namespace {

template <typename ScalarT>
__hostdev__ inline int
getCubeType(const ScalarT *sdfValues) {
    int cubeType = 0;
    if (sdfValues[0] < 0) {
        cubeType |= 1;
    }
    if (sdfValues[1] < 0) {
        cubeType |= 2;
    }
    if (sdfValues[2] < 0) {
        cubeType |= 4;
    }
    if (sdfValues[3] < 0) {
        cubeType |= 8;
    }
    if (sdfValues[4] < 0) {
        cubeType |= 16;
    }
    if (sdfValues[5] < 0) {
        cubeType |= 32;
    }
    if (sdfValues[6] < 0) {
        cubeType |= 64;
    }
    if (sdfValues[7] < 0) {
        cubeType |= 128;
    }
    return cubeType;
}

// sdfInterp snaps a vertex to a voxel centre when an endpoint's field - level is within this of
// zero (or the endpoint values are this close); the backward repeats the test. Mirrored in Python
// as fvdb.functional._meshing._MC_SNAP_EPS.
constexpr float kSnapEps = 1.0e-5f;

template <typename ScalarT>
__hostdev__ inline nanovdb::math::Vec4<ScalarT>
sdfInterp(const nanovdb::math::Vec3<ScalarT> p1,
          const nanovdb::math::Vec3<ScalarT> p2,
          ScalarT valp1,
          ScalarT valp2) {
    if (std::abs(0.0f - valp1) < kSnapEps) {
        return nanovdb::math::Vec4<ScalarT>(p1[0], p1[1], p1[2], 1.0);
    }

    if (std::abs(0.0f - valp2) < kSnapEps) {
        return nanovdb::math::Vec4<ScalarT>(p2[0], p2[1], p2[2], 0.0);
    }

    if (std::abs(valp1 - valp2) < kSnapEps) {
        return nanovdb::math::Vec4<ScalarT>(p1[0], p1[1], p1[2], 1.0);
    }

    const ScalarT w2 = (0.0 - valp1) / (valp2 - valp1);
    const ScalarT w1 = 1 - w2;

    return nanovdb::math::Vec4<ScalarT>(
        p1[0] * w1 + p2[0] * w2, p1[1] * w1 + p2[1] * w2, p1[2] * w1 + p2[2] * w2, w1);
}

template <typename ScalarT>
__hostdev__ inline void
fillVertList(nanovdb::math::Vec4<ScalarT> *vert_list,
             int edge_config,
             nanovdb::math::Vec3<ScalarT> *points,
             ScalarT *sdf_vals) {
    if (edge_config & 1) {
        vert_list[0] = sdfInterp(points[0], points[1], sdf_vals[0], sdf_vals[1]);
    }
    if (edge_config & 2) {
        vert_list[1] = sdfInterp(points[1], points[2], sdf_vals[1], sdf_vals[2]);
    }
    if (edge_config & 4) {
        vert_list[2] = sdfInterp(points[2], points[3], sdf_vals[2], sdf_vals[3]);
    }
    if (edge_config & 8) {
        vert_list[3] = sdfInterp(points[3], points[0], sdf_vals[3], sdf_vals[0]);
    }
    if (edge_config & 16) {
        vert_list[4] = sdfInterp(points[4], points[5], sdf_vals[4], sdf_vals[5]);
    }
    if (edge_config & 32) {
        vert_list[5] = sdfInterp(points[5], points[6], sdf_vals[5], sdf_vals[6]);
    }
    if (edge_config & 64) {
        vert_list[6] = sdfInterp(points[6], points[7], sdf_vals[6], sdf_vals[7]);
    }
    if (edge_config & 128) {
        vert_list[7] = sdfInterp(points[7], points[4], sdf_vals[7], sdf_vals[4]);
    }
    if (edge_config & 256) {
        vert_list[8] = sdfInterp(points[0], points[4], sdf_vals[0], sdf_vals[4]);
    }
    if (edge_config & 512) {
        vert_list[9] = sdfInterp(points[1], points[5], sdf_vals[1], sdf_vals[5]);
    }
    if (edge_config & 1024) {
        vert_list[10] = sdfInterp(points[2], points[6], sdf_vals[2], sdf_vals[6]);
    }
    if (edge_config & 2048) {
        vert_list[11] = sdfInterp(points[3], points[7], sdf_vals[3], sdf_vals[7]);
    }
}

template <typename ScalarType, template <typename T, int32_t D> typename TensorAccessor>
__hostdev__ void
countVerticesCallback(int32_t batchIdx,
                      int32_t leafIdx,
                      int32_t voxelIdx,
                      int32_t channelIdx,
                      BatchGridAccessor batchAccessor,
                      TensorAccessor<ScalarType, 1> sdf,
                      ScalarType level,
                      TensorAccessor<int64_t, 1> nVertices) {
    const nanovdb::OnIndexGrid *grid = batchAccessor.grid(batchIdx);
    const typename nanovdb::OnIndexGrid::LeafNodeType &leaf =
        grid->tree().template getFirstNode<0>()[leafIdx];
    const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(voxelIdx);

    auto base    = leaf.getValue(voxelIdx) - 1 + batchAccessor.voxelOffset(batchIdx);
    auto gridAcc = grid->getAccessor();

    ScalarType sdfValues[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nanovdb::Coord vCoord = ijk + nanovdb::Coord(marchingCubesCubeRelTable[i][0],
                                                     marchingCubesCubeRelTable[i][1],
                                                     marchingCubesCubeRelTable[i][2]);
        if (gridAcc.isActive(vCoord)) {
            sdfValues[i] =
                sdf[batchAccessor.voxelOffset(batchIdx) + gridAcc.getValue(vCoord) - 1] - level;
        } else {
            // Incomplete cube, return
            return;
        }
    }

    int cubeType    = getCubeType(sdfValues);
    nVertices[base] = marchingCubesNumVertsTable[cubeType];
}

template <typename ScalarType, template <typename T, int32_t D> typename TensorAccessor>
__hostdev__ void
meshingCubeCallback(int32_t batchIdx,
                    int32_t leafIdx,
                    int32_t voxelIdx,
                    int32_t channelIdx,
                    BatchGridAccessor batchAccessor,
                    TensorAccessor<ScalarType, 1> sdf,
                    ScalarType level,
                    TensorAccessor<int64_t, 1> countCsum,
                    TensorAccessor<ScalarType, 3> triangles,
                    TensorAccessor<int64_t, 3> vertIds) {
    const nanovdb::OnIndexGrid *grid = batchAccessor.grid(batchIdx);
    const typename nanovdb::OnIndexGrid::LeafNodeType &leaf =
        grid->tree().template getFirstNode<0>()[leafIdx];
    const nanovdb::Coord ijk      = leaf.offsetToGlobalCoord(voxelIdx);
    VoxelCoordTransform transform = batchAccessor.primalTransform(batchIdx);

    auto base    = leaf.getValue(voxelIdx) - 1 + batchAccessor.voxelOffset(batchIdx);
    auto gridAcc = grid->getAccessor();

    ScalarType sdfValues[8];
    int64_t pointIds[8];
    nanovdb::math::Vec3<ScalarType> points[8];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nanovdb::Coord vCoord = ijk + nanovdb::Coord(marchingCubesCubeRelTable[i][0],
                                                     marchingCubesCubeRelTable[i][1],
                                                     marchingCubesCubeRelTable[i][2]);
        if (gridAcc.isActive(vCoord)) {
            pointIds[i]  = batchAccessor.voxelOffset(batchIdx) + gridAcc.getValue(vCoord) - 1;
            sdfValues[i] = sdf[pointIds[i]] - level;
            points[i]    = transform.applyInv(static_cast<ScalarType>(vCoord[0]),
                                           static_cast<ScalarType>(vCoord[1]),
                                           static_cast<ScalarType>(vCoord[2]));
        } else {
            // Incomplete cube, return
            return;
        }
    }

    int cubeType   = getCubeType(sdfValues);
    int edgeConfig = marchingCubesEdgeTable[cubeType];
    if (edgeConfig == 0)
        return;

    nanovdb::math::Vec4<ScalarType> vertList[12];
    fillVertList(vertList, edgeConfig, points, sdfValues);

    // Write triangles to array.
    for (int i = 0; marchingCubesTriTable[cubeType][i] != -1; i += 3) {
        int64_t triangleIdx = countCsum[base] / 3 + i / 3;
#pragma unroll
        for (int vi = 0; vi < 3; ++vi) {
            int64_t vlid = marchingCubesTriTable[cubeType][i + vi];
            for (int d = 0; d < 3; ++d) {
                triangles[triangleIdx][vi][d] = vertList[vlid][d];
            }
            int64_t vid0 = pointIds[marchingCubesE2iTable[vlid][0]];
            int64_t vid1 = pointIds[marchingCubesE2iTable[vlid][1]];
            if (vid0 < vid1) {
                int64_t t = vid1;
                vid1      = vid0;
                vid0      = t;
            }
            vertIds[triangleIdx][vi][0] = batchIdx;
            vertIds[triangleIdx][vi][1] = vid0;
            vertIds[triangleIdx][vi][2] = vid1;
        }
    }
}

template <torch::DeviceType DeviceTag>
std::vector<JaggedTensor>
MarchingCubes(const GridBatchData &batchHdl, const torch::Tensor &sdf, double level) {
    batchHdl.checkDevice(sdf);
    TORCH_CHECK_TYPE(sdf.is_floating_point(), "field must have a floating point type");
    TORCH_CHECK(sdf.dim() == 1,
                std::string("Expected field to have 1 dimension (shape (n,)) but got ") +
                    std::to_string(sdf.dim()) + " dimensions");

    auto longOpts           = torch::TensorOptions().dtype(torch::kLong).device(sdf.device());
    auto scalarOpts         = torch::TensorOptions().dtype(sdf.dtype()).device(sdf.device());
    torch::Tensor nVertices = torch::zeros({sdf.size(0)}, longOpts);

    // Count the number of vertices

    AT_DISPATCH_V2(
        sdf.scalar_type(),
        "countVertices",
        AT_WRAP([&] {
            // auto batchAcc     = gridBatchAccessor<DeviceTag>(batchHdl);
            auto sdfAcc       = tensorAccessor<DeviceTag, scalar_t, 1>(sdf);
            auto nVerticesAcc = tensorAccessor<DeviceTag, int64_t, 1>(nVertices);
            if constexpr (DeviceTag == torch::kCUDA) {
                auto cb = [=] __device__(int32_t bidx,
                                         int32_t lidx,
                                         int32_t vidx,
                                         int32_t cidx,
                                         BatchGridAccessor batchAcc) {
                    countVerticesCallback<scalar_t, TorchRAcc64>(bidx,
                                                                 lidx,
                                                                 vidx,
                                                                 cidx,
                                                                 batchAcc,
                                                                 sdfAcc,
                                                                 static_cast<scalar_t>(level),
                                                                 nVerticesAcc);
                };
                forEachVoxelCUDA<128>(1, batchHdl, cb);
            } else {
                auto cb = [=](int32_t bidx,
                              int32_t lidx,
                              int32_t vidx,
                              int32_t cidx,
                              BatchGridAccessor batchAcc) {
                    countVerticesCallback<scalar_t, TorchAcc>(bidx,
                                                              lidx,
                                                              vidx,
                                                              cidx,
                                                              batchAcc,
                                                              sdfAcc,
                                                              static_cast<scalar_t>(level),
                                                              nVerticesAcc);
                };
                forEachVoxelCPU(1, batchHdl, cb);
            }
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        c10::kHalf);

    // cumsum to determine starting position.
    torch::Tensor countCsum = torch::cumsum(nVertices, 0);
    int64_t nTriangles      = countCsum[-1].item<int64_t>() / 3;
    countCsum               = torch::roll(countCsum, {1});
    countCsum[0]            = 0;

    // Generate triangles
    torch::Tensor triangles = torch::empty({nTriangles, 3, 3}, scalarOpts);
    torch::Tensor vertIds   = torch::empty({nTriangles, 3, 3}, longOpts);

    if (nTriangles > 0) {
        AT_DISPATCH_V2(
            sdf.scalar_type(),
            "meshingCubes",
            AT_WRAP([&] {
                auto sdfAcc       = tensorAccessor<DeviceTag, scalar_t, 1>(sdf);
                auto countCsumAcc = tensorAccessor<DeviceTag, int64_t, 1>(countCsum);
                auto trianglesAcc = tensorAccessor<DeviceTag, scalar_t, 3>(triangles);
                auto vertIdsAcc   = tensorAccessor<DeviceTag, int64_t, 3>(vertIds);

                if constexpr (DeviceTag == torch::kCUDA) {
                    auto cb = [=] __device__(int32_t bidx,
                                             int32_t lidx,
                                             int32_t vidx,
                                             int32_t cidx,
                                             BatchGridAccessor batchAcc) {
                        meshingCubeCallback<scalar_t, TorchRAcc64>(bidx,
                                                                   lidx,
                                                                   vidx,
                                                                   cidx,
                                                                   batchAcc,
                                                                   sdfAcc,
                                                                   static_cast<scalar_t>(level),
                                                                   countCsumAcc,
                                                                   trianglesAcc,
                                                                   vertIdsAcc);
                    };
                    forEachVoxelCUDA<128>(1, batchHdl, cb);
                } else {
                    auto cb = [=](int32_t bidx,
                                  int32_t lidx,
                                  int32_t vidx,
                                  int32_t cidx,
                                  BatchGridAccessor batchAcc) {
                        meshingCubeCallback<scalar_t, TorchAcc>(bidx,
                                                                lidx,
                                                                vidx,
                                                                cidx,
                                                                batchAcc,
                                                                sdfAcc,
                                                                static_cast<scalar_t>(level),
                                                                countCsumAcc,
                                                                trianglesAcc,
                                                                vertIdsAcc);
                    };
                    forEachVoxelCPU(1, batchHdl, cb);
                }
            }),
            AT_EXPAND(AT_FLOATING_TYPES),
            c10::kHalf);
    }

    // Flatten
    triangles = triangles.view({-1, 3});
    vertIds   = vertIds.view({-1, 3});

    // Merge triangles by detecting the same vertex position.
    //  (sort to keep lexicographical order with batch-dim first)
    auto unqRet                = torch::unique_dim(vertIds, 0, true, true);
    torch::Tensor unqVertIdx   = std::get<0>(unqRet);
    torch::Tensor unqTriangles = std::get<1>(unqRet);

    torch::Tensor vertices = torch::zeros({unqVertIdx.size(0), 3}, scalarOpts);
    vertices.index_put_({unqTriangles}, triangles);

    // Compute batch index for vertices and triangles
    unqTriangles = unqTriangles.view({-1, 3});
    torch::Tensor vBatchIdx =
        unqVertIdx.index({torch::indexing::Slice(), 0}).to(fvdb::JIdxScalarType);
    torch::Tensor tBatchIdx = vBatchIdx.index({unqTriangles.index({torch::indexing::Slice(), 0})})
                                  .to(fvdb::JIdxScalarType);

    JaggedTensor retVertices = JaggedTensor::from_data_indices_and_list_ids_unsafe(
        vertices, vBatchIdx, batchHdl.jlidx(), batchHdl.batchSize(), batchHdl.batchSize());
    JaggedTensor retTriangles = JaggedTensor::from_data_indices_and_list_ids_unsafe(
        unqTriangles, tBatchIdx, batchHdl.jlidx(), batchHdl.batchSize(), batchHdl.batchSize());
    JaggedTensor retUniqueVertices = JaggedTensor::from_data_indices_and_list_ids_unsafe(
        unqVertIdx, vBatchIdx, batchHdl.jlidx(), batchHdl.batchSize(), batchHdl.batchSize());

    // Fix triangle indices per mesh
    int64_t cumNumVerts = 0;
    for (int i = 1; i < batchHdl.batchSize(); i += 1) {
        cumNumVerts += retVertices.index({i - 1}).jdata().size(0);
        retTriangles.index({i}).jdata().sub_(cumNumVerts);
    }

    return {retVertices, retTriangles, retUniqueVertices};
}

constexpr int kBackwardBlockDim      = DEFAULT_BLOCK_DIM;
constexpr int64_t kBackwardMaxBlocks = int64_t(1) << 16; // grid-stride beyond this

/// One thread per vertex (grid-stride): the field gradient of the vertex its edge key names. The
/// vertex is v = p_a + t (p_b - p_a), t = f_a / (f_a - f_b), f = field - level, so
///     dL/df_a = -f_b / (f_a - f_b)^2 <g, e>
///     dL/df_b =  f_a / (f_a - f_b)^2 <g, e>
/// with e = p_b - p_a = (ijk_b - ijk_a) * voxelSize, taken exactly from the integer coordinates
/// (not as a difference of rounded world positions, which loses precision far from the origin).
/// f and the snap tests repeat the forward's ScalarT arithmetic (meshingCubeCallback and
/// sdfInterp), so a vertex the forward snapped to a voxel centre gets no gradient. The endpoints'
/// coordinates come from the batch's VoxelBlockManagers, decoded in registers from the keys'
/// batch-wide voxel indices, so no per-voxel coordinate array is materialised.
template <typename ScalarT, typename AccT>
    requires std::is_floating_point_v<AccT> &&
             (std::is_floating_point_v<ScalarT> || std::is_same_v<ScalarT, c10::Half>)
__global__ void __launch_bounds__(kBackwardBlockDim)
marchingCubesBackwardKernel(const BatchVbm vbm,
                            const BatchVbmLayout layout,
                            const ScalarT *__restrict__ field,
                            const int64_t *__restrict__ edgeKeys,
                            const ScalarT *__restrict__ gradVertices,
                            int64_t numVertices,
                            ScalarT level,
                            AccT *__restrict__ gradField) {
    using VbmT = nanovdb::tools::cuda::VoxelBlockManager<VbmCache::kLog2BlockWidth>;
    for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < numVertices;
         v += int64_t(gridDim.x) * blockDim.x) {
        const int64_t bi = edgeKeys[3 * v + 0];
        const int64_t ia = edgeKeys[3 * v + 1];
        const int64_t ib = edgeKeys[3 * v + 2];
        // Keys from marchingCubes always satisfy these asserts (here and below); the op is public,
        // so check before any read.
        CUDA_KERNEL_ASSERT(bi >= 0 && bi < vbm.numGrids);
        CUDA_KERNEL_ASSERT(ia >= layout.voxelOffsets[bi] && ia < layout.voxelOffsets[bi + 1]);
        CUDA_KERNEL_ASSERT(ib >= layout.voxelOffsets[bi] && ib < layout.voxelOffsets[bi + 1]);

        const ScalarT valA = field[ia] - level;
        const ScalarT valB = field[ib] - level;
        if (std::abs(0.0f - valA) < kSnapEps || std::abs(0.0f - valB) < kSnapEps ||
            std::abs(valA - valB) < kSnapEps) {
            continue; // sdfInterp snapped this vertex to a voxel centre
        }
        // The forward emits only edges whose endpoints differ in sign; this also catches a level
        // other than the forward's, including a non-finite one.
        CUDA_KERNEL_ASSERT((valA < ScalarT(0)) != (valB < ScalarT(0)));

        const nanovdb::OnIndexGrid *grid = layout.acc.grid(bi);
        const int64_t voxelBase          = layout.voxelOffsets[bi];
        const uint64_t blockBase         = layout.blockBase(bi);
        auto coordOf                     = [&](int64_t featureIdx) {
            const uint64_t i  = uint64_t(featureIdx - voxelBase); // 0-based voxel in the grid
            const uint64_t b  = i >> VbmCache::kLog2BlockWidth;
            const uint64_t vb = blockBase + b;
            uint32_t leafIndex;
            uint16_t voxelOffset;
            VbmT::decodeInverseMap(grid,
                                   vbm.firstLeafID[vb],
                                   vbm.jumpMap + vb * VbmCache::kJumpMapWordCount,
                                   1 + b * VbmCache::kBlockWidth,
                                   int(i & (VbmCache::kBlockWidth - 1)),
                                   leafIndex,
                                   voxelOffset);
            // In range by the asserts above, as in DualContour's gatherFusedKernel
            CUDA_KERNEL_ASSERT(leafIndex != VbmT::UnusedLeafIndex);
            return grid->tree().template getFirstNode<0>()[leafIndex].offsetToGlobalCoord(
                voxelOffset);
        };
        const nanovdb::Coord edgeIjk = coordOf(ib) - coordOf(ia);
        CUDA_KERNEL_ASSERT(abs(edgeIjk[0]) + abs(edgeIjk[1]) + abs(edgeIjk[2]) == 1); // a cube edge
        const nanovdb::Vec3d &voxSize = layout.acc.voxelSize(bi);

        AccT gDotEdge = 0;
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            gDotEdge += AccT(gradVertices[3 * v + d]) * (AccT(edgeIjk[d]) * AccT(voxSize[d]));
        }
        const AccT fa    = AccT(valA);
        const AccT fb    = AccT(valB);
        const AccT denom = fa - fb;
        const AccT coef  = gDotEdge / (denom * denom);
        gpuAtomicAddNoReturn(&gradField[ia], -fb * coef);
        gpuAtomicAddNoReturn(&gradField[ib], fa * coef);
    }
}

} // anonymous namespace

std::vector<JaggedTensor>
marchingCubes(const GridBatchData &batchHdl, const JaggedTensor &field, double level) {
    TORCH_CHECK_VALUE(
        field.ldim() == 1,
        "Expected field to have 1 list dimension, i.e. be a single list of coordinate values, but got",
        field.ldim(),
        "list dimensions");
    TORCH_CHECK_TYPE(field.is_floating_point(), "field must have a floating point type");
    TORCH_CHECK_VALUE(field.numel() == batchHdl.totalVoxels(), "Value count not match!");
    TORCH_CHECK_VALUE(field.num_outer_lists() == batchHdl.batchSize(), "Batch size not match!");
    torch::Tensor fieldJdata = field.jdata();
    if (fieldJdata.dim() == 0) {
        fieldJdata = fieldJdata.unsqueeze(0);
    }
    if (fieldJdata.dim() != 1) {
        fieldJdata = fieldJdata.squeeze();
    }
    TORCH_CHECK(fieldJdata.dim() == 1,
                std::string("Expected field to have 1 effective dimension but got ") +
                    std::to_string(field.rdim()) + " dimensions");
    batchHdl.checkDevice(field);
    return FVDB_DISPATCH_KERNEL_DEVICE(
        field.device(), [&]() { return MarchingCubes<DeviceTag>(batchHdl, fieldJdata, level); });
}

torch::Tensor
marchingCubesBackward(const GridBatchData &batchHdl,
                      const torch::Tensor &field,
                      const torch::Tensor &edgeKeys,
                      const torch::Tensor &gradVertices,
                      double level) {
    TORCH_CHECK(field.device().is_cuda(), "marching_cubes_backward requires a CUDA device");
    batchHdl.checkDevice(field);
    TORCH_CHECK_TYPE(field.scalar_type() == torch::kFloat16 ||
                         field.scalar_type() == torch::kFloat32 ||
                         field.scalar_type() == torch::kFloat64,
                     "field must be float16, float32 or float64");
    TORCH_CHECK_VALUE(field.numel() == batchHdl.totalVoxels(),
                      "field must have one value per voxel of the grid batch");
    TORCH_CHECK_VALUE(edgeKeys.dim() == 2 && edgeKeys.size(1) == 3 &&
                          edgeKeys.scalar_type() == torch::kInt64,
                      "edge keys must be an int64 tensor of shape (V, 3)");
    TORCH_CHECK_VALUE(gradVertices.dim() == 2 && gradVertices.size(1) == 3 &&
                          gradVertices.size(0) == edgeKeys.size(0),
                      "vertex gradients must have shape (V, 3) matching the edge keys");
    TORCH_CHECK_TYPE(gradVertices.scalar_type() == field.scalar_type(),
                     "vertex gradients must have the field's dtype");
    TORCH_CHECK_VALUE(edgeKeys.device() == field.device() &&
                          gradVertices.device() == field.device(),
                      "edge keys and vertex gradients must be on the field's device");

    const c10::cuda::CUDAGuard deviceGuard(field.device());
    const torch::Tensor fieldFlat = field.reshape({-1}).contiguous();
    const torch::Tensor keys      = edgeKeys.contiguous();
    const torch::Tensor grads     = gradVertices.contiguous();
    const int64_t numVertices     = keys.size(0);
    // Half accumulates in float32 (atomics on half are slow and lose precision), the others in
    // their own type.
    const auto accType =
        field.scalar_type() == torch::kFloat16 ? torch::kFloat32 : field.scalar_type();
    torch::Tensor gradField = torch::zeros({fieldFlat.size(0)}, field.options().dtype(accType));
    if (numVertices > 0) {
        const BatchVbm &vbm         = batchHdl.vbm();
        const BatchVbmLayout layout = BatchVbmLayout::of(batchHdl);
        const int64_t blocks =
            std::min<int64_t>(GET_BLOCKS(numVertices, kBackwardBlockDim), kBackwardMaxBlocks);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_V2(
            fieldFlat.scalar_type(),
            "marchingCubesBackward",
            AT_WRAP([&] {
                using AccT =
                    std::conditional_t<std::is_same_v<scalar_t, c10::Half>, float, scalar_t>;
                marchingCubesBackwardKernel<scalar_t, AccT>
                    <<<int(blocks), kBackwardBlockDim, 0, stream>>>(
                        vbm,
                        layout,
                        fieldFlat.const_data_ptr<scalar_t>(),
                        keys.const_data_ptr<int64_t>(),
                        grads.const_data_ptr<scalar_t>(),
                        numVertices,
                        static_cast<scalar_t>(level),
                        gradField.data_ptr<AccT>());
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }),
            AT_EXPAND(AT_FLOATING_TYPES),
            c10::kHalf);
    }
    return gradField.to(field.scalar_type());
}

} // namespace ops
} // namespace detail
} // namespace fvdb
