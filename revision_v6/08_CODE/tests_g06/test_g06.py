"""G06 acceptance tests (adaptive skew-adjoint DG combined-force operator).

Run from the package root:  python -m pytest 08_CODE/tests_g06 -q
The Hermite-sector test needs the submitted repository; set G06_SOURCE_ROOT
(default: two directories above the package root, i.e. D:\\Paper_SNN_MQCLE).
"""
import os
import pathlib
import sys

import numpy as np
import pytest

CODE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from hgcp import g06_checks as C  # noqa: E402
from hgcp import legendre as lg  # noqa: E402

SOURCE_ROOT = os.environ.get("G06_SOURCE_ROOT", str(CODE.parents[1]))


def test_reference_derivative_matrix_closed_form_matches_quadrature():
    for p in range(9):
        assert np.abs(lg.derivative_matrix(p) - lg.derivative_matrix_quadrature(p)).max() < 1e-12


def test_two_scale():
    assert C.check_two_scale()["pass"]


def test_skew_on_all_mesh_cases():
    r = C.check_skew()
    bad = {k: v for k, v in r.items() if isinstance(v, dict) and not v["pass"]}
    assert r["pass"], bad


def test_negative_control_detected():
    r = C.check_negative_control()
    assert r["pass"] and r["min_detected_residual"] > 1e-3


def test_polynomial_consistency():
    assert C.check_consistency()["pass"]


def test_galerkin_restriction_of_conforming_operator():
    assert C.check_galerkin()["pass"]


def test_chebyshev_certified_against_dense_references():
    r = C.check_chebyshev()
    assert r["pass"]
    assert all(c["Lambda_cert"] >= c["norm2_L"] for c in r["cases"])


def test_graph_locality_and_patch_assembly():
    assert C.check_locality()["pass"]


def test_trace_balance_and_trace_exact_polynomial():
    assert C.check_trace()["pass"]


def test_noncommuting_splitting_is_not_exact():
    r = C.check_noncommuting()
    assert r["pass"] and r["lie_err"][0] > 1e-4


@pytest.mark.skipif(not (pathlib.Path(SOURCE_ROOT) / "src" / "mqcle").is_dir(),
                    reason="submitted repository not found")
def test_physical_hermite_sector():
    assert C.check_sector(SOURCE_ROOT)["pass"]


@pytest.mark.skipif(os.environ.get("G06_SKIP_SYMBOLIC") == "1", reason="symbolic check disabled")
def test_symbolic_exact_assembly():
    pytest.importorskip("sympy")
    assert C.check_symbolic()["pass"]
