"""G07 Test A: mesh-transfer identities and operator structure on dynamically adapted meshes.

Run from the package root:  python -m pytest 08_CODE/tests_g07 -q
"""
import pathlib
import sys

CODE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from hgcp import g07_checks as C  # noqa: E402


def test_transfer_identities():
    r = C.check_transfer_identities()
    assert r["pass"], r["worst"]
    assert r["transfers_tested"] >= 15


def test_adapted_operators_skew_galerkin_lambda():
    r = C.check_adapted_operators()
    assert r["pass"], [m for m in r["meshes"] if not m["pass"]]


def test_periodic_patch_locality_with_wraparound():
    r = C.check_periodic_patch_locality()
    assert r["pass"], r["cases"]
