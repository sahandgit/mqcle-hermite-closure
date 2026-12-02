"""G12-F self-tests (registration 02_ALGORITHMS/G12F_REGISTRATION.md): forward-only reference = PF-PBME of the CCT path;
label rules incl. N; null calibration of resolved labels; registry."""
import math
from pathlib import Path
import numpy as np
from reviewer_pipeline import g12f, seeds
from reviewer_pipeline.g12e import R95


def test_reference_unit_equals_cct_pbme():
    u = {"uid": "t", "kind": "R", "P0": 10, "times": [150.0, 300.0], "B": 12, "master_seed": 1, "spawn_key": [9, 0, 7, 0, 0]}
    r = g12f._unit_r(u); d = g12f._unit_d(dict(u, kind="D", h=1.0)); diff = float(np.max(np.abs(r["p2"] - d["O"][:, 1, :])))
    assert diff < 1e-12, diff
    return {"max_abs_diff": diff}


def test_label_rules():
    sP = 2e-4; S = lambda sD: [[sP * sP, sP * sP], [sP * sP, sP * sP + sD * sD]]
    cases = {"I": (-0.04, 0.043, 1e-3, True), "N": (-0.006, 1e-4, 1e-3, True), "E": (-0.0014, 0.0037, 8e-4, True), "I2": (0.0109, -0.0106, 1e-3, True), "X": (-0.04, 0.043, 1e-3, False)}
    got = {k: g12f.label(eP, eP + D, S(sD), 1e-6, R95, D, sD, ok) for k, (eP, D, sD, ok) in cases.items()}
    assert got == {"I": "I", "N": "N", "E": "E", "I2": "I", "X": "X"}, got
    g = np.random.default_rng(3); eP0, sD = -0.01, 2e-3; res = 0
    for _ in range(20000):
        eP = eP0 + sP * g.standard_normal(); D = sD * g.standard_normal(); res += g12f.label(eP, eP + D, S(sD), 1e-6, R95, D, sD, True) in ("I", "W")
    assert res / 20000 <= 0.05, res / 20000
    return {"labels": got, "null_resolved_rate": res / 20000}


def test_registry_g12f():
    import yaml
    root = Path(__file__).resolve().parents[3]; sc = yaml.safe_load((root / "configs" / "g12f.yaml").read_text())
    U = g12f.registry(sc); r = seeds.check_registry(U, int(sc["master_seed"])); kinds = {k: sum(u["kind"] == k for u in U) for k in ("D", "Dref", "R")}
    assert not r["duplicates"], r["duplicates"][:3]; assert kinds == {"D": 350, "Dref": 3, "R": 40}, kinds
    assert {u["spawn_key"][2] for u in U} == {5, 6}
    return {"units": len(U), "kinds": kinds}
