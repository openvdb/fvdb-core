// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <fvdb/Config.h>
#include <fvdb/FVDB.h>
#include <fvdb/detail/GridBatchDataFactory.h>
#include <fvdb/detail/ops/convolution/ConvolutionGeometry.h>
#include <fvdb/detail/ops/convolution/GatherScatterDefault.h>
#include <fvdb/detail/ops/convolution/MaskedIGemm.h>
#include <fvdb/detail/ops/convolution/PredGatherIGemm.h>
#include <fvdb/detail/utils/nanovdb/TorchNanoConversions.h>

#include <nanovdb/NanoVDB.h>

#include <c10/cuda/CUDAFunctions.h>
#include <torch/extension.h>
#include <torch/version.h>

#include <cuda_runtime_api.h>

void bind_grid_batch_data(py::module &m);
void bind_grid_batch_ops(py::module &m);
void bind_jagged_tensor(py::module &m);
void bind_gaussian_splat_ops(py::module &m);
void bind_viewer(py::module &m);
void bind_persistent_tsdf_state(py::module &m);

#define __FVDB__BUILDER_INNER(FUNC_NAME, FUNC_STR, LSHAPE_TYPE)                           \
    m.def(                                                                                \
        FUNC_STR,                                                                         \
        [](const LSHAPE_TYPE &lshape,                                                     \
           std::optional<const std::vector<int64_t>> &rshape,                             \
           std::optional<torch::ScalarType> dtype,                                        \
           std::optional<torch::Device> device,                                           \
           bool requires_grad,                                                            \
           bool pin_memory) {                                                             \
            const torch::Device device_     = device.value_or(torch::kCPU);               \
            const torch::ScalarType dtype_  = dtype.value_or(torch::kFloat32);            \
            const torch::TensorOptions opts = torch::TensorOptions()                      \
                                                  .dtype(dtype_)                          \
                                                  .device(device_)                        \
                                                  .requires_grad(requires_grad)           \
                                                  .pinned_memory(pin_memory);             \
            const std::vector<int64_t> rshape_ = rshape.value_or(std::vector<int64_t>()); \
            return fvdb::FUNC_NAME(lshape, rshape_, opts);                                \
        },                                                                                \
        py::arg("lshape"),                                                                \
        py::arg("rshape")        = std::nullopt,                                          \
        py::arg("dtype")         = std::nullopt,                                          \
        py::arg("device")        = std::nullopt,                                          \
        py::arg("requires_grad") = false,                                                 \
        py::arg("pin_memory")    = false);                                                   \
    m.def(                                                                                \
        FUNC_STR,                                                                         \
        [](const LSHAPE_TYPE &lshape,                                                     \
           std::optional<const std::vector<int64_t>> &rshape,                             \
           std::optional<torch::ScalarType> dtype,                                        \
           std::optional<std::string> device,                                             \
           bool requires_grad,                                                            \
           bool pin_memory) {                                                             \
            torch::Device device_(device.value_or("cpu"));                                \
            if (device_.is_cuda() && !device_.has_index()) {                              \
                device_.set_index(c10::cuda::current_device());                           \
            }                                                                             \
            const torch::ScalarType dtype_  = dtype.value_or(torch::kFloat32);            \
            const torch::TensorOptions opts = torch::TensorOptions()                      \
                                                  .dtype(dtype_)                          \
                                                  .device(device_)                        \
                                                  .requires_grad(requires_grad)           \
                                                  .pinned_memory(pin_memory);             \
            const std::vector<int64_t> rshape_ = rshape.value_or(std::vector<int64_t>()); \
            return fvdb::FUNC_NAME(lshape, rshape_, opts);                                \
        },                                                                                \
        py::arg("lshape"),                                                                \
        py::arg("rshape")        = std::nullopt,                                          \
        py::arg("dtype")         = std::nullopt,                                          \
        py::arg("device")        = std::nullopt,                                          \
        py::arg("requires_grad") = false,                                                 \
        py::arg("pin_memory")    = false);

#define __FVDB__BUILDER(FUNC_NAME, FUNC_STR)                         \
    __FVDB__BUILDER_INNER(FUNC_NAME, FUNC_STR, std::vector<int64_t>) \
    __FVDB__BUILDER_INNER(FUNC_NAME, FUNC_STR, std::vector<std::vector<int64_t>>)
void
bind_jt_build_functions(py::module &m) {
    // clang-format off
    __FVDB__BUILDER(jrand, "jrand")
    __FVDB__BUILDER(jrandn, "jrandn")
    __FVDB__BUILDER(jzeros, "jzeros")
    __FVDB__BUILDER(jones, "jones")
    __FVDB__BUILDER(jempty, "jempty")
    // clang-format on
}
#undef __FVDB__BUILDER_INNER
#undef __FVDB__BUILDER

namespace {

nanovdb::Coord
vecToCoord(const std::vector<int32_t> &v) {
    TORCH_CHECK_VALUE(v.size() == 3, "Expected a list of 3 integers, got ", v.size());
    return nanovdb::Coord(v[0], v[1], v[2]);
}

nanovdb::Vec3d
vecToVec3d(const std::vector<double> &v) {
    TORCH_CHECK_VALUE(v.size() == 3, "Expected a list of 3 doubles, got ", v.size());
    return nanovdb::Vec3d(v[0], v[1], v[2]);
}

std::vector<nanovdb::Vec3d>
vecsToVec3ds(const std::vector<std::vector<double>> &vecs) {
    std::vector<nanovdb::Vec3d> result;
    result.reserve(vecs.size());
    for (const auto &v: vecs) {
        result.push_back(vecToVec3d(v));
    }
    return result;
}

nanovdb::Coord
pyToCoord(const torch::Tensor &t) {
    torch::Tensor s = t.squeeze().cpu();
    if (s.dim() == 0) {
        auto v = s.item().toLong();
        return nanovdb::Coord(v, v, v);
    }
    return fvdb::tensorToCoord(s);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    bind_grid_batch_data(m);
    bind_grid_batch_ops(m);
    bind_jagged_tensor(m);
    bind_gaussian_splat_ops(m);
    bind_viewer(m);
    bind_persistent_tsdf_state(m);

    //
    // Utility functions
    //

    // volume rendering
    // TODO: (@fwilliams) JaggedTensor interface
    m.def("volume_render_fwd",
          &fvdb::volumeRenderForward,
          py::arg("sigmas"),
          py::arg("rgbs"),
          py::arg("deltaTs"),
          py::arg("ts"),
          py::arg("packInfo"),
          py::arg("transmittanceThresh"),
          py::arg("needsBackward"));

    m.def("volume_render_bwd",
          &fvdb::volumeRenderBackward,
          py::arg("dLdOpacity"),
          py::arg("dLdDepth"),
          py::arg("dLdRgb"),
          py::arg("dLdWs"),
          py::arg("sigmas"),
          py::arg("rgbs"),
          py::arg("ws"),
          py::arg("deltas"),
          py::arg("ts"),
          py::arg("packInfo"),
          py::arg("opacity"),
          py::arg("depth"),
          py::arg("rgb"),
          py::arg("transmittanceThresh"));

    // Concatenate grids or jagged tensors
    m.def("jcat",
          py::overload_cast<const std::vector<c10::intrusive_ptr<fvdb::GridBatchData>> &>(
              &fvdb::jcat),
          py::arg("grid_batches"));
    m.def("jcat",
          py::overload_cast<const std::vector<fvdb::JaggedTensor> &, std::optional<int64_t>>(
              &fvdb::jcat),
          py::arg("jagged_tensors"),
          py::arg("dim") = std::nullopt);

    // Static grid construction
    m.def(
        "gridbatch_from_points",
        [](const fvdb::JaggedTensor &points,
           const std::vector<std::vector<double>> &voxel_sizes,
           const std::vector<std::vector<double>> &origins) {
            return fvdb::gridbatch_from_points(
                points, vecsToVec3ds(voxel_sizes), vecsToVec3ds(origins));
        },
        py::arg("points"),
        py::arg("voxel_sizes"),
        py::arg("origins"));
    m.def(
        "gridbatch_from_nearest_voxels_to_points",
        [](const fvdb::JaggedTensor &points,
           const std::vector<std::vector<double>> &voxel_sizes,
           const std::vector<std::vector<double>> &origins) {
            return fvdb::gridbatch_from_nearest_voxels_to_points(
                points, vecsToVec3ds(voxel_sizes), vecsToVec3ds(origins));
        },
        py::arg("points"),
        py::arg("voxel_sizes"),
        py::arg("origins"));
    m.def(
        "gridbatch_from_ijk",
        [](const fvdb::JaggedTensor &ijk,
           const std::vector<std::vector<double>> &voxel_sizes,
           const std::vector<std::vector<double>> &origins) {
            return fvdb::gridbatch_from_ijk(ijk, vecsToVec3ds(voxel_sizes), vecsToVec3ds(origins));
        },
        py::arg("ijk"),
        py::arg("voxel_sizes"),
        py::arg("origins"));
    m.def(
        "gridbatch_from_dense",
        [](const int64_t numGrids,
           const std::vector<int32_t> &denseDims,
           const std::vector<int32_t> &ijkMin,
           const std::vector<std::vector<double>> &voxel_sizes,
           const std::vector<std::vector<double>> &origins,
           std::optional<torch::Tensor> mask,
           const std::string &device) {
            return fvdb::gridbatch_from_dense(numGrids,
                                              vecToCoord(denseDims),
                                              vecToCoord(ijkMin),
                                              vecsToVec3ds(voxel_sizes),
                                              vecsToVec3ds(origins),
                                              mask,
                                              fvdb::parseDeviceString(device));
        },
        py::arg("num_grids"),
        py::arg("dense_dims"),
        py::arg("ijk_min"),
        py::arg("voxel_sizes"),
        py::arg("origins"),
        py::arg("mask")   = std::nullopt,
        py::arg("device") = "cpu");

    m.def(
        "gridbatch_from_mesh",
        [](const fvdb::JaggedTensor &vertices,
           const fvdb::JaggedTensor &faces,
           const std::vector<std::vector<double>> &voxel_sizes,
           const std::vector<std::vector<double>> &origins) {
            return fvdb::gridbatch_from_mesh(
                vertices, faces, vecsToVec3ds(voxel_sizes), vecsToVec3ds(origins));
        },
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("voxel_sizes") = 1.0,
        py::arg("origins")     = torch::zeros({3}));

    // Empty grid batch construction
    m.def(
        "create_from_empty",
        [](const std::string &device) {
            return fvdb::detail::makeEmptyGridBatchData(fvdb::parseDeviceString(device));
        },
        py::arg("device") = "cpu");
    m.def(
        "create_from_empty",
        [](const std::string &device,
           const std::vector<double> &voxel_size,
           const std::vector<double> &origin) {
            return fvdb::detail::makeEmptyGridBatchData(
                fvdb::parseDeviceString(device), vecToVec3d(voxel_size), vecToVec3d(origin));
        },
        py::arg("device"),
        py::arg("voxel_size"),
        py::arg("origin"));
    m.def(
        "create_from_empty",
        [](const std::string &device,
           const std::vector<std::vector<double>> &voxel_sizes,
           const std::vector<std::vector<double>> &origins) {
            return fvdb::detail::makeEmptyGridBatchData(
                fvdb::parseDeviceString(device), vecsToVec3ds(voxel_sizes), vecsToVec3ds(origins));
        },
        py::arg("device"),
        py::arg("voxel_sizes"),
        py::arg("origins"));

    // Loading and saving grids
    m.def("load",
          py::overload_cast<const std::string &,
                            const std::vector<uint64_t> &,
                            const torch::Device &,
                            bool>(&fvdb::load),
          py::arg("path"),
          py::arg("indices"),
          py::arg("device")  = torch::kCPU,
          py::arg("verbose") = false);
    m.def(
        "load",
        [](const std::string &path, uint64_t index, const torch::Device &device, bool verbose) {
            std::vector<uint64_t> indices{index};
            return fvdb::load(path, indices, device, verbose);
        },
        py::arg("path"),
        py::arg("index"),
        py::arg("device")  = torch::kCPU,
        py::arg("verbose") = false);
    m.def("load",
          py::overload_cast<const std::string &,
                            const std::vector<std::string> &,
                            const torch::Device &,
                            bool>(&fvdb::load),
          py::arg("path"),
          py::arg("names"),
          py::arg("device")  = torch::kCPU,
          py::arg("verbose") = false);
    m.def(
        "load",
        [](const std::string &path,
           const std::string &name,
           const torch::Device &device,
           bool verbose) {
            std::vector<std::string> names{name};
            return fvdb::load(path, names, device, verbose);
        },
        py::arg("path"),
        py::arg("name"),
        py::arg("device")  = torch::kCPU,
        py::arg("verbose") = false);
    m.def("load",
          py::overload_cast<const std::string &, const torch::Device &, bool>(&fvdb::load),
          py::arg("path"),
          py::arg("device")  = torch::kCPU,
          py::arg("verbose") = false);

    m.def(
        "load",
        [](const std::string &path,
           const std::vector<uint64_t> &indices,
           const std::string &device,
           bool verbose) {
            return fvdb::load(path, indices, fvdb::parseDeviceString(device), verbose);
        },
        py::arg("path"),
        py::arg("indices"),
        py::arg("device")  = "cpu",
        py::arg("verbose") = false);
    m.def(
        "load",
        [](const std::string &path, uint64_t index, const std::string &device, bool verbose) {
            std::vector<uint64_t> indices{index};
            return fvdb::load(path, indices, fvdb::parseDeviceString(device), verbose);
        },
        py::arg("path"),
        py::arg("index"),
        py::arg("device")  = torch::kCPU,
        py::arg("verbose") = false);

    m.def(
        "load",
        [](const std::string &path,
           const std::vector<std::string> &names,
           const std::string &device,
           bool verbose) {
            return fvdb::load(path, names, fvdb::parseDeviceString(device), verbose);
        },
        py::arg("path"),
        py::arg("names"),
        py::arg("device")  = "cpu",
        py::arg("verbose") = false);
    m.def(
        "load",
        [](const std::string &path,
           const std::string &name,
           const std::string &device,
           bool verbose) {
            std::vector<std::string> names{name};
            return fvdb::load(path, names, fvdb::parseDeviceString(device), verbose);
        },
        py::arg("path"),
        py::arg("name"),
        py::arg("device")  = torch::kCPU,
        py::arg("verbose") = false);

    m.def(
        "load",
        [](const std::string &path, const std::string &device, bool verbose) {
            return fvdb::load(path, fvdb::parseDeviceString(device), verbose);
        },
        py::arg("path"),
        py::arg("device")  = "cpu",
        py::arg("verbose") = false);

    py::class_<fvdb::NanoVDBGridMetadata>(m, "NanoVDBGridMetadata")
        .def_readonly("name", &fvdb::NanoVDBGridMetadata::name)
        .def_readonly("type", &fvdb::NanoVDBGridMetadata::type)
        .def_readonly("grid_class", &fvdb::NanoVDBGridMetadata::gridClass)
        .def_readonly("voxel_count", &fvdb::NanoVDBGridMetadata::voxelCount)
        .def_property_readonly("voxel_size",
                               [](const fvdb::NanoVDBGridMetadata &meta) {
                                   return std::make_tuple(
                                       meta.voxelSize[0], meta.voxelSize[1], meta.voxelSize[2]);
                               })
        .def_property_readonly("index_bbox_min",
                               [](const fvdb::NanoVDBGridMetadata &meta) {
                                   return std::make_tuple(meta.indexBBoxMin[0],
                                                          meta.indexBBoxMin[1],
                                                          meta.indexBBoxMin[2]);
                               })
        .def_property_readonly("index_bbox_max",
                               [](const fvdb::NanoVDBGridMetadata &meta) {
                                   return std::make_tuple(meta.indexBBoxMax[0],
                                                          meta.indexBBoxMax[1],
                                                          meta.indexBBoxMax[2]);
                               })
        .def("__repr__", [](const fvdb::NanoVDBGridMetadata &meta) {
            return "NanoVDBGridMetadata(name='" + meta.name + "', type='" + meta.type +
                   "', grid_class='" + meta.gridClass +
                   "', voxel_count=" + std::to_string(meta.voxelCount) + ")";
        });

    m.def("read_metadata",
          &fvdb::read_metadata,
          py::arg("path"),
          "Read per-grid metadata from a .nvdb file without loading voxel data.");

    m.def("save",
          py::overload_cast<const std::string &,
                            const fvdb::GridBatchData &,
                            const std::optional<fvdb::JaggedTensor> &,
                            const std::vector<std::string> &,
                            bool,
                            bool>(&fvdb::save),
          py::arg("path"),
          py::arg("grid_batch"),
          py::arg("data")       = py::none(),
          py::arg("names")      = std::vector<std::string>(),
          py::arg("compressed") = false,
          py::arg("verbose")    = false);
    m.def("save",
          py::overload_cast<const std::string &,
                            const fvdb::GridBatchData &,
                            const std::optional<fvdb::JaggedTensor> &,
                            const std::string &,
                            bool,
                            bool>(&fvdb::save),
          py::arg("path"),
          py::arg("grid_batch"),
          py::arg("data")       = py::none(),
          py::arg("name")       = std::string(),
          py::arg("compressed") = false,
          py::arg("verbose")    = false);

    m.def("morton", &fvdb::morton, py::arg("ijk"));
    m.def("hilbert", &fvdb::hilbert, py::arg("ijk"));

    /*
              py::overload_cast<const std::vector<int64_t>&,
                                std::optional<const std::vector<int64_t>>&,
                                std::optional<torch::ScalarType>,
                                std::optional<torch::Device>,
                                bool, bool>(
    */
    bind_jt_build_functions(m);

    // Global config
    py::class_<fvdb::Config>(m, "config")
        .def_property_static(
            "enable_ultra_sparse_acceleration",
            [](py::object) { return fvdb::Config::global().ultraSparseAccelerationEnabled(); },
            [](py::object, bool enabled) {
                fvdb::Config::global().setUltraSparseAcceleration(enabled);
            })
        .def_property_static(
            "pedantic_error_checking",
            [](py::object) { return fvdb::Config::global().pedanticErrorCheckingEnabled(); },
            [](py::object, bool enabled) {
                fvdb::Config::global().setPedanticErrorChecking(enabled);
            });

    // Build-time version information exposed to Python
    auto version =
        m.def_submodule("version", "Build-time version information for fVDB dependencies.");
    version.attr("nanovdb") = py::str(std::to_string(NANOVDB_MAJOR_VERSION_NUMBER) + "." +
                                      std::to_string(NANOVDB_MINOR_VERSION_NUMBER) + "." +
                                      std::to_string(NANOVDB_PATCH_VERSION_NUMBER));
    version.attr("cuda")    = py::str(std::to_string(CUDART_VERSION / 1000) + "." +
                                   std::to_string((CUDART_VERSION % 1000) / 10));
    version.attr("torch")   = py::str(TORCH_VERSION);

    // -----------------------------------------------------------------------
    // Convolution geometry and GatherScatterDefault: Python-side autograd
    // -----------------------------------------------------------------------

    using ConvGeometry = fvdb::detail::ops::ConvolutionGeometry;
    using GSDTopo      = fvdb::detail::ops::GatherScatterDefaultTopology;

    py::class_<ConvGeometry>(m, "ConvolutionGeometry")
        .def(py::init([](const torch::Tensor &kernelSize, const torch::Tensor &stride) {
                 return ConvGeometry(pyToCoord(kernelSize), pyToCoord(stride));
             }),
             py::arg("kernel_size"),
             py::arg("stride"))
        .def_property_readonly("kernel_size",
                               [](const ConvGeometry &geometry) {
                                   const auto &size = geometry.kernelSize();
                                   return std::vector<int>{size[0], size[1], size[2]};
                               })
        .def_property_readonly("stride",
                               [](const ConvGeometry &geometry) {
                                   const auto &stride = geometry.stride();
                                   return std::vector<int>{stride[0], stride[1], stride[2]};
                               })
        .def_property_readonly("dilation",
                               [](const ConvGeometry &) {
                                   const auto dilation = ConvGeometry::dilation();
                                   return std::vector<int>{dilation[0], dilation[1], dilation[2]};
                               })
        .def_property_readonly("padding_before",
                               [](const ConvGeometry &geometry) {
                                   const auto &padding = geometry.paddingBefore();
                                   return std::vector<int>{padding[0], padding[1], padding[2]};
                               })
        .def_property_readonly("padding_after",
                               [](const ConvGeometry &geometry) {
                                   const auto &padding = geometry.paddingAfter();
                                   return std::vector<int>{padding[0], padding[1], padding[2]};
                               })
        .def_property_readonly("registration_offset",
                               [](const ConvGeometry &) {
                                   const auto registration = ConvGeometry::registrationOffset();
                                   return std::vector<int>{
                                       registration[0], registration[1], registration[2]};
                               })
        .def_property_readonly(
            "semantics_version",
            [](const ConvGeometry &) { return ConvGeometry::semanticsVersion(); })
        .def_property_readonly("kernel_volume", &ConvGeometry::kernelVolume)
        .def_property_readonly("phase_policy",
                               [](const ConvGeometry &) { return "torch_same_phase"; });

    py::class_<GSDTopo>(m, "GatherScatterDefaultTopology")
        .def_readonly("gather_indices", &GSDTopo::gatherIndices)
        .def_readonly("scatter_indices", &GSDTopo::scatterIndices)
        .def_readonly("offsets", &GSDTopo::offsets)
        .def_readonly("feature_total_voxels", &GSDTopo::featureTotalVoxels)
        .def_readonly("output_total_voxels", &GSDTopo::outputTotalVoxels)
        .def_readonly("kernel_volume", &GSDTopo::kernelVolume)
        .def_readonly("total_pairs", &GSDTopo::totalPairs)
        .def_property_readonly("kernel_size",
                               [](const GSDTopo &t) {
                                   return std::vector<int>{
                                       t.kernelSize[0], t.kernelSize[1], t.kernelSize[2]};
                               })
        .def_property_readonly("stride",
                               [](const GSDTopo &t) {
                                   return std::vector<int>{t.stride[0], t.stride[1], t.stride[2]};
                               })
        .def_property_readonly("is_transposed", [](const GSDTopo &t) {
            return t.direction == fvdb::detail::ops::ConvDirection::Transposed;
        });

    m.def("gs_reverse_topology",
          &fvdb::detail::ops::reverseGatherScatterDefaultTopology,
          "Return a constant-time reversed view of a gather-scatter topology.",
          py::arg("topology"));

    // --- Forward topology + conv ---

    m.def(
        "gs_build_topology",
        [](const fvdb::GridBatchData &feature_grid,
           const fvdb::GridBatchData &output_grid,
           const torch::Tensor &kernelSize,
           const torch::Tensor &stride) -> GSDTopo {
            return fvdb::detail::ops::gatherScatterDefaultSparseConvTopology(
                feature_grid, output_grid, pyToCoord(kernelSize), pyToCoord(stride));
        },
        "Build the forward gather-scatter default topology.",
        py::arg("feature_grid"),
        py::arg("output_grid"),
        py::arg("kernel_size"),
        py::arg("stride"));

    m.def(
        "gs_conv",
        [](torch::Tensor features, torch::Tensor weights, const GSDTopo &topo) -> torch::Tensor {
            return fvdb::detail::ops::gatherScatterDefaultSparseConv(features, weights, topo);
        },
        "Gather-scatter default forward sparse convolution using precomputed topology.",
        py::arg("features"),
        py::arg("weights"),
        py::arg("topology"));

    m.def(
        "gs_conv_backward",
        [](torch::Tensor grad_output,
           torch::Tensor features,
           torch::Tensor weights,
           const GSDTopo &topo) -> std::tuple<torch::Tensor, torch::Tensor> {
            return fvdb::detail::ops::gatherScatterDefaultSparseConvBackward(
                grad_output, features, weights, topo);
        },
        "Gather-scatter default backward sparse convolution using precomputed topology.",
        py::arg("grad_output"),
        py::arg("features"),
        py::arg("weights"),
        py::arg("topology"));

    // --- Transposed topology + conv ---

    m.def(
        "gs_build_transpose_topology",
        [](const fvdb::GridBatchData &feature_grid,
           const fvdb::GridBatchData &output_grid,
           const torch::Tensor &kernelSize,
           const torch::Tensor &stride) -> GSDTopo {
            return fvdb::detail::ops::gatherScatterDefaultSparseConvTransposeTopology(
                feature_grid, output_grid, pyToCoord(kernelSize), pyToCoord(stride));
        },
        "Build the transposed gather-scatter default topology.",
        py::arg("feature_grid"),
        py::arg("output_grid"),
        py::arg("kernel_size"),
        py::arg("stride"));

    m.def(
        "gs_conv_transpose",
        [](torch::Tensor features, torch::Tensor weights, const GSDTopo &topo) -> torch::Tensor {
            return fvdb::detail::ops::gatherScatterDefaultSparseConvTranspose(
                features, weights, topo);
        },
        "Gather-scatter default transposed sparse convolution using precomputed topology.",
        py::arg("features"),
        py::arg("weights"),
        py::arg("topology"));

    m.def(
        "gs_conv_transpose_backward",
        [](torch::Tensor grad_output,
           torch::Tensor features,
           torch::Tensor weights,
           const GSDTopo &topo) -> std::tuple<torch::Tensor, torch::Tensor> {
            return fvdb::detail::ops::gatherScatterDefaultSparseConvTransposeBackward(
                grad_output, features, weights, topo);
        },
        "Gather-scatter default transposed backward sparse convolution.",
        py::arg("grad_output"),
        py::arg("features"),
        py::arg("weights"),
        py::arg("topology"));

    // -----------------------------------------------------------------------
    // PredGatherIGemm convolution (CUTLASS IGEMM, SM80+)
    // -----------------------------------------------------------------------

    m.def(
        "pred_gather_igemm_conv",
        [](torch::Tensor features,
           torch::Tensor weights,
           const fvdb::GridBatchData &feature_grid,
           const fvdb::GridBatchData &output_grid,
           int kernel_size,
           int stride) -> torch::Tensor {
            return fvdb::detail::ops::predGatherIGemmSparseConv(
                features, weights, feature_grid, output_grid, kernel_size, stride);
        },
        "PredGatherIGemm forward sparse convolution (SM80 CUTLASS IGEMM).",
        py::arg("features"),
        py::arg("weights"),
        py::arg("feature_grid"),
        py::arg("output_grid"),
        py::arg("kernel_size"),
        py::arg("stride"));

    // --- Masked implicit GEMM ---

    using MIGTopo = fvdb::detail::ops::MaskedIGemmTopology;
    py::class_<MIGTopo>(m, "MaskedIGemmTopology")
        .def_readonly("neighbor_map", &MIGTopo::neighborMap)
        .def_readonly("sorted_rows", &MIGTopo::sortedRows)
        .def_readonly("row_masks", &MIGTopo::rowMasks)
        .def_readonly("pair_in", &MIGTopo::pairIn)
        .def_readonly("pair_out", &MIGTopo::pairOut)
        .def_readonly("pair_offsets", &MIGTopo::pairOffsets)
        .def_readonly("output_total_voxels", &MIGTopo::outputTotalVoxels)
        .def_readonly("feature_total_voxels", &MIGTopo::featureTotalVoxels)
        .def_property_readonly("reverse_map",
                               [](const MIGTopo &t) -> std::optional<torch::Tensor> {
                                   if (!t.reverse)
                                       return std::nullopt;
                                   return t.reverse->neighborMap;
                               })
        .def_property_readonly("neighbor_offsets",
                               [](const MIGTopo &t) -> std::optional<torch::Tensor> {
                                   if (!t.neighborOffsets.defined())
                                       return std::nullopt;
                                   return t.neighborOffsets;
                               })
        .def_property_readonly("reverse_offsets",
                               [](const MIGTopo &t) -> std::optional<torch::Tensor> {
                                   if (!t.reverse || !t.reverse->neighborOffsets.defined())
                                       return std::nullopt;
                                   return t.reverse->neighborOffsets;
                               })
        .def_readonly("kernel_volume", &MIGTopo::kernelVolume)
        .def_property_readonly("kernel_size", [](const MIGTopo &t) {
            return std::vector<int>{t.kernelSize[0], t.kernelSize[1], t.kernelSize[2]};
        });

    m.def(
        "masked_igemm_build_topology",
        [](const fvdb::GridBatchData &featureGrid,
           const fvdb::GridBatchData &outputGrid,
           const torch::Tensor &kernelSize,
           const torch::Tensor &stride) -> MIGTopo {
            return fvdb::detail::ops::maskedIGemmSparseConvTopology(
                featureGrid, outputGrid, pyToCoord(kernelSize), pyToCoord(stride));
        },
        "Build the masked implicit GEMM topology from output_grid's voxels to feature_grid's.",
        py::arg("feature_grid"),
        py::arg("output_grid"),
        py::arg("kernel_size"),
        py::arg("stride"));

    m.def(
        "masked_igemm_conv",
        [](torch::Tensor features,
           torch::Tensor weights,
           std::optional<torch::Tensor> bias,
           const MIGTopo &topo,
           bool transposed,
           bool precise) -> torch::Tensor {
            return fvdb::detail::ops::maskedIGemmSparseConv(
                features, weights, bias, topo, transposed, precise);
        },
        "Masked implicit GEMM sparse convolution with an optional fused bias. transposed runs "
        "from the topology's output rows to its input rows. precise computes float32 as 3xTF32.",
        py::arg("features"),
        py::arg("weights"),
        py::arg("bias"),
        py::arg("topology"),
        py::arg("transposed") = false,
        py::arg("precise")    = false);

    m.def(
        "masked_igemm_conv_backward",
        [](torch::Tensor grad_output,
           torch::Tensor features,
           torch::Tensor weights,
           const MIGTopo &topo,
           bool need_features,
           bool need_weights,
           bool transposed,
           bool precise) -> std::tuple<std::optional<torch::Tensor>, std::optional<torch::Tensor>> {
            auto [gf, gw] = fvdb::detail::ops::maskedIGemmSparseConvBackward(grad_output,
                                                                             features,
                                                                             weights,
                                                                             topo,
                                                                             need_features,
                                                                             need_weights,
                                                                             transposed,
                                                                             precise);
            return {gf.defined() ? std::optional<torch::Tensor>(gf) : std::nullopt,
                    gw.defined() ? std::optional<torch::Tensor>(gw) : std::nullopt};
        },
        "Backward of masked_igemm_conv: (grad_features, grad_weights), None where not needed.",
        py::arg("grad_output"),
        py::arg("features"),
        py::arg("weights"),
        py::arg("topology"),
        py::arg("need_features") = true,
        py::arg("need_weights")  = true,
        py::arg("transposed")    = false,
        py::arg("precise")       = false);

    m.def("masked_igemm_supports",
          &fvdb::detail::ops::maskedIGemmSupports,
          "True when masked_igemm_conv supports these channel counts and dtype on the device.",
          py::arg("in_channels"),
          py::arg("out_channels"),
          py::arg("dtype"),
          py::arg("device"));

    m.def(
        "_masked_igemm_set_test_overrides",
        [](std::optional<int> splits,
           std::optional<int> weightRowSplits,
           std::optional<bool> localRowOrder,
           std::optional<bool> vbmIteration,
           std::optional<int64_t> probeBatchRows) {
            fvdb::detail::ops::setMaskedIGemmTestOverrides(
                {splits, weightRowSplits, localRowOrder, vbmIteration, probeBatchRows});
        },
        "For tests: force masked_igemm choices that otherwise depend on grid size, kernel size and the "
        "device. "
        "Call with no arguments to restore the heuristics.",
        py::arg("splits")            = py::none(),
        py::arg("weight_row_splits") = py::none(),
        py::arg("local_row_order")   = py::none(),
        py::arg("vbm_iteration")     = py::none(),
        py::arg("probe_batch_rows")  = py::none());
}

TORCH_LIBRARY(fvdb, m) {
    m.class_<fvdb::JaggedTensor>("JaggedTensor");
    m.class_<fvdb::GridBatchData>("GridBatchData");

    m.def("_copy_image_to_device(Tensor image, Device device) -> Tensor");

    m.def("_fused_l1_loss(Tensor img1, Tensor img2) -> Tensor");
    m.def(
        "_fused_l1_loss_backward(Tensor img1, Tensor img2, Tensor grad_loss, bool need_img1, bool need_img2) -> (Tensor?, Tensor?)");

    m.def(
        "_fused_ssim(float C1, float C2, Tensor img1, Tensor img2, bool train) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def(
        "_fused_ssim_backward(Tensor img1, Tensor img2, Tensor dL_dmap, Tensor dm_dmu1, Tensor dm_dsigma1_sq, Tensor dm_dsigma12) -> Tensor");

    m.def(
        "_fused_l1_ssim(Tensor img1, Tensor img2, float ssim_weight, float C1, float C2, bool train, bool normalize_target=False) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def(
        "_fused_l1_ssim_backward(Tensor img1, Tensor img2, Tensor grad_loss, Tensor dm_dmu1, Tensor dm_dsigma1_sq, Tensor dm_dsigma12, float ssim_weight, bool normalize_target=False) -> Tensor");
}
