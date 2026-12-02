"""G08 acceptance tests (decision controller).  Set G06_SOURCE_ROOT to the submitted repository root."""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp import g08_checks as C  # noqa: E402

ROOT = os.environ.get("G06_SOURCE_ROOT", str(pathlib.Path(__file__).resolve().parents[3]))


def test_identities():
    r = C.check_identities()
    assert r["pass"], r


def test_continuum_duhamel():
    r = C.check_continuum_duhamel()
    assert r["pass"], r


def test_dg_duhamel_and_state_bound():
    r = C.check_dg_duhamel()
    assert r["pass"], [c for c in r["cases"] if not c["pass"]]


def test_hermite_lift():
    r = C.check_hermite_lift(ROOT)
    assert r["pass"], r


def test_controller_cases():
    r = C.check_controller_cases()
    assert r["pass"], {k: v for k, v in r["expectations"].items() if not v}
