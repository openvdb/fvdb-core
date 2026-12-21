// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
#include <fvdb/detail/ops/SamplePointsGrad.h>
#include <fvdb/detail/utils/AccessorHelpers.cuh>
#include <fvdb/detail/utils/BezierInterpolationWithGradIterator.h>
#include <fvdb/detail/utils/ForEachCPU.h>
#include <fvdb/detail/utils/TrilinearStencil.h>
#include <fvdb/detail/utils/Utils.h>
#include <fvdb/detail/utils/cuda/ForEachCUDA.cuh>
#include <fvdb/detail/utils/cuda/ForEachPrivateUse1.cuh>

#include <ATen/OpMathType.h>

#include <concepts>
#include <cstdint>

namespace fvdb {
namespace detail {
namespace ops {

// Not in an anonymous namespace: nvcc rejects extended __device__ lambdas whose enclosing function
// has internal linkage.
namespace samplepointsgrad {

enum class Stencil { Trilinear, Bezier };

// sum_c weights[c] * row[c], accumulated in MathType.
template <typename MathType, typename RowT, typename WeightsT>
    requires std::floating_point<MathType> &&
             requires(const RowT &r, const WeightsT &w, int64_t c) {
                 static_cast<MathType>(r[c]);
                 static_cast<MathType>(w[c]);
             }
__hostdev__ inline MathType
contractChannels(const RowT &row, const WeightsT &weights, int64_t numChannels) {
    MathType acc = MathType(0);
    for (int64_t c = 0; c < numChannels; ++c) {
        acc += static_cast<MathType>(weights[c]) * static_cast<MathType>(row[c]);
    }
    return acc;
}

// One thread per point: the world-space gradient of sum_c pointWeights[p, c] * s_c(x_p), where s
// interpolates gridData with the stencil's weights w_v(x). That gradient is
// sum_v grad_x w_v(x) * <pointWeights[p], gridData[v]>, so each stencil voxel costs one channel
// contraction and three multiply-adds, and nothing per channel leaves registers.
template <Stencil S,
          typename ScalarType,
          template <typename T, int32_t D> typename JaggedAccessor,
          template <typename T, int32_t D> typename TensorAccessor>
__hostdev__ void
samplePointsGradCallback(int32_t bidx,
                         int32_t eidx,
                         JaggedAccessor<ScalarType, 2> points,
                         TensorAccessor<ScalarType, 2> gridData,
                         TensorAccessor<ScalarType, 2> pointWeights,
                         BatchGridAccessor batchAccessor,
                         TensorAccessor<ScalarType, 2> outGradPoints,
                         int64_t numChannels) {
    using MathType = at::opmath_type<ScalarType>;

    const auto &pointsData               = points.data();
    const nanovdb::OnIndexGrid *grid     = batchAccessor.grid(bidx);
    const VoxelCoordTransform &transform = batchAccessor.primalTransform(bidx);
    const int64_t baseOffset             = batchAccessor.voxelOffset(bidx);
    auto gridAcc                         = grid->tree().getAccessor();

    const nanovdb::math::Vec3<MathType> xyz =
        transform.apply(static_cast<MathType>(pointsData[eidx][0]),
                        static_cast<MathType>(pointsData[eidx][1]),
                        static_cast<MathType>(pointsData[eidx][2]));
    const auto gradTransform = transform.template applyGrad<MathType>(xyz);
    const auto weightsRow    = pointWeights[eidx];

    MathType acc[3] = {MathType(0), MathType(0), MathType(0)};
    if constexpr (S == Stencil::Trilinear) {
        int64_t indices[8] = {};
        MathType weights[8];
        MathType gradWeights[8][3];
        const uint8_t activeMask = resolveTrilinearStencilWithGrad(
            xyz, gridAcc, baseOffset, indices, weights, gradWeights);
#pragma unroll
        for (int corner = 0; corner < 8; ++corner) {
            if (activeMask & (1 << corner)) {
                const MathType dot =
                    contractChannels<MathType>(gridData[indices[corner]], weightsRow, numChannels);
                acc[0] += gradWeights[corner][0] * dot;
                acc[1] += gradWeights[corner][1] * dot;
                acc[2] += gradWeights[corner][2] * dot;
            }
        }
    } else {
        for (auto it = BezierInterpolationWithGradIterator<MathType>(xyz); it.isValid(); ++it) {
            const nanovdb::Coord ijk = it->first;
            if (!gridAcc.isActive(ijk)) {
                continue;
            }
            const nanovdb::math::Vec4<MathType> wXYZ = it->second;
            const int64_t index = static_cast<int64_t>(gridAcc.getValue(ijk)) - 1 + baseOffset;
            const MathType dot =
                contractChannels<MathType>(gridData[index], weightsRow, numChannels);
            acc[0] += wXYZ[1] * dot;
            acc[1] += wXYZ[2] * dot;
            acc[2] += wXYZ[3] * dot;
        }
    }
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        outGradPoints[eidx][d] = static_cast<ScalarType>(acc[d] * gradTransform[d]);
    }
}

template <Stencil S, torch::DeviceType DeviceTag, typename scalar_t>
torch::Tensor
samplePointsGradImpl(const GridBatchData &batchHdl,
                     const JaggedTensor &points,
                     const torch::Tensor &gridData,
                     const torch::Tensor &pointWeights) {
    const torch::Tensor gridDataReshape = featureCoalescedView(gridData).contiguous(); // [N, C]
    const int64_t numChannels           = gridDataReshape.size(1);
    const torch::Tensor weightsReshape =
        pointWeights.reshape({points.rsize(0), numChannels}).contiguous();             // [B*M, C]
    torch::Tensor outGradPoints =
        torch::zeros({points.rsize(0), 3}, points.jdata().options().requires_grad(false));

    auto batchAcc         = gridBatchAccessor<DeviceTag>(batchHdl);
    auto gridDataAcc      = tensorAccessor<DeviceTag, scalar_t, 2>(gridDataReshape);
    auto weightsAcc       = tensorAccessor<DeviceTag, scalar_t, 2>(weightsReshape);
    auto outGradPointsAcc = tensorAccessor<DeviceTag, scalar_t, 2>(outGradPoints);

    if constexpr (DeviceTag == torch::kCUDA || DeviceTag == torch::kPrivateUse1) {
        auto cb = [=] __device__(int32_t bidx,
                                 int32_t eidx,
                                 int32_t,
                                 JaggedRAcc64<scalar_t, 2> pts) {
            samplePointsGradCallback<S, scalar_t, JaggedRAcc64, TorchRAcc64>(
                bidx, eidx, pts, gridDataAcc, weightsAcc, batchAcc, outGradPointsAcc, numChannels);
        };
        if constexpr (DeviceTag == torch::kCUDA) {
            forEachJaggedElementChannelCUDA<scalar_t, 2>(int64_t(1), points, cb);
        } else {
            forEachJaggedElementChannelPrivateUse1<scalar_t, 2>(int64_t(1), points, cb);
        }
    } else {
        auto cb = [=](int32_t bidx, int32_t eidx, int32_t, JaggedAcc<scalar_t, 2> pts) {
            samplePointsGradCallback<S, scalar_t, JaggedAcc, TorchAcc>(
                bidx, eidx, pts, gridDataAcc, weightsAcc, batchAcc, outGradPointsAcc, numChannels);
        };
        forEachJaggedElementChannelCPU<scalar_t, 2>(int64_t(1), points, cb);
    }
    return outGradPoints;
}

template <Stencil S>
torch::Tensor
samplePointsGrad(const GridBatchData &batchHdl,
                 const JaggedTensor &points,
                 const torch::Tensor &gridData,
                 const torch::Tensor &pointWeights) {
    batchHdl.checkNonEmptyGrid();
    batchHdl.checkDevice(points);
    batchHdl.checkDevice(gridData);
    batchHdl.checkDevice(pointWeights);
    points.check_valid();
    // The kernel reads grid jidx[p], the point's tensor index: keep it inside the batch. (The
    // sample and splat forwards do not check this; any points they handled pass.)
    TORCH_CHECK_VALUE(points.num_tensors() <= batchHdl.batchSize(),
                      "points have more tensors than the grid batch has grids");
    TORCH_CHECK_TYPE(points.is_floating_point(), "points must have a floating point type");
    TORCH_CHECK_TYPE(points.dtype() == gridData.dtype() && points.dtype() == pointWeights.dtype(),
                     "points, data and point weights must have the same type");
    TORCH_CHECK_VALUE(points.rdim() == 2 && points.rsize(1) == 3,
                      "points must have shape [B*M, 3]");
    TORCH_CHECK_VALUE(gridData.dim() >= 2 && gridData.size(0) == batchHdl.totalVoxels(),
                      "data must have shape [N, *] with one row per voxel of the grid batch");
    TORCH_CHECK_VALUE(pointWeights.dim() == gridData.dim() &&
                          pointWeights.size(0) == points.rsize(0) &&
                          pointWeights.sizes().slice(1) == gridData.sizes().slice(1),
                      "point weights must have shape [B*M, *] with the data's trailing shape");
    TORCH_CHECK(points.numel() > 0, "Empty tensor (points)");
    TORCH_CHECK(gridData.numel() > 0, "Empty tensor (data)");
    return FVDB_DISPATCH_KERNEL(points.device(), [&]() {
        return AT_DISPATCH_V2(points.scalar_type(),
                              "samplePointsGrad",
                              AT_WRAP([&] {
                                  return samplePointsGradImpl<S, DeviceTag, scalar_t>(
                                      batchHdl, points, gridData, pointWeights);
                              }),
                              AT_EXPAND(AT_FLOATING_TYPES),
                              c10::kHalf);
    });
}

} // namespace samplepointsgrad

torch::Tensor
sampleTrilinearPointsGrad(const GridBatchData &batchHdl,
                          const JaggedTensor &points,
                          const torch::Tensor &gridData,
                          const torch::Tensor &pointWeights) {
    return samplepointsgrad::samplePointsGrad<samplepointsgrad::Stencil::Trilinear>(
        batchHdl, points, gridData, pointWeights);
}

torch::Tensor
sampleBezierPointsGrad(const GridBatchData &batchHdl,
                       const JaggedTensor &points,
                       const torch::Tensor &gridData,
                       const torch::Tensor &pointWeights) {
    return samplepointsgrad::samplePointsGrad<samplepointsgrad::Stencil::Bezier>(
        batchHdl, points, gridData, pointWeights);
}

} // namespace ops
} // namespace detail
} // namespace fvdb
