# SPDX-License-Identifier: GPL-3.0-only
# Licensed under the GNU General Public License v3.0. See LICENSE.

from setuptools import Extension, setup
import pybind11

extension = Extension(
    "integration",
    ["cpp_translation.cpp"],
    include_dirs=[pybind11.get_include()],
    language="c++",
    extra_compile_args=["-O3", "-std=c++17", "-fopenmp", "-march=native"],
    extra_link_args=["-fopenmp"],
)

setup(name="integration", version="0.1.0", ext_modules=[extension])
