// SPDX-License-Identifier: GPL-3.0-only
// Licensed under the GNU General Public License v3.0. See LICENSE.

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
#include "calculations.cpp"

PYBIND11_MODULE(integration, m) {
    m.def(
        "apparent_integration",
        &apparent_integration,
        "Integrate temperature field apperate",
        py::arg("x"),
        py::arg("tau"),
        py::arg("iterations"),
        py::arg("T_0"),
        py::arg("num_threads") = 1,
        py::arg("schedule") = "static");
    m.def(
        "implicit_integration",
        &implicit_integration,
        "Integrate temperature field impicit",
        py::arg("x"),
        py ::arg("tau"),
        py::arg("iterations"),
        py::arg("T_0"),
        py::arg("num_threads") = 1);
    m.def(
        "implicit_integration_cascade",
        &implicit_integration_cascade,
        "Integrate temperature field with the implicit cascade method",
        py::arg("x"),
        py::arg("tau"),
        py::arg("iterations"),
        py::arg("T_0"),
        py::arg("num_threads") = 1,
        py::arg("schedule") = "static");
    m.def(
        "implicit_integration_jacobi",
        &implicit_integration_jacobi,
        "Integrate temperature field with the implicit Jacobi method",
        py::arg("x"),
        py::arg("tau"),
        py::arg("iterations"),
        py::arg("T_0"),
        py::arg("num_threads") = 1,
        py::arg("schedule") = "static");
    m.def(
        "nonlinear_implicit_integration",
        &nonlinear_implicit_integration,
        "Integrate the nonlinear heat equation with an implicit scheme",
        py::arg("x"),
        py::arg("tau"),
        py::arg("iterations"),
        py::arg("T_0"),
        py::arg("sigma") = 0.5,
        py::arg("beta") = 0.5,
        py::arg("nonlinear_iterations") = 3,
        py::arg("num_threads") = 1);
}