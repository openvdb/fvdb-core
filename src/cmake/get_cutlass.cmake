# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

CPMAddPackage(
    NAME cutlass
    GITHUB_REPOSITORY NVIDIA/cutlass
    GIT_TAG v4.2.1
    DOWNLOAD_ONLY YES
)

# We don't build and install the cutlass package, it is header only. If we install it,
# It wants to build a bunch of tests and examples that take a long time to compile.
# Instead, we just add the headers to the include path and create an interface target.
if(cutlass_ADDED)
    add_library(cutlass INTERFACE)
    target_include_directories(cutlass INTERFACE
        ${cutlass_SOURCE_DIR}/include
        ${cutlass_SOURCE_DIR}/tools/util/include)
endif()
