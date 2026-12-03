# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
# CI test for the PyTorch 2.15 setup (#907); do not merge.


def pytest_addoption(parser):
    parser.addoption(
        "--doc-dirs",
        action="append",
        default=None,
        help="Directories of markdown files to scan for API ref validation "
        "(relative to repo root). Repeatable. Default: docs/TEACHME, docs/tutorials",
    )
