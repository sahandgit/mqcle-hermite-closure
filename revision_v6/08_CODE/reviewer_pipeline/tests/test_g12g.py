"""G12-G self-tests (registration 02_ALGORITHMS/G12G_REGISTRATION.md): orbit layout and consistency with independent PF-CCT
calls; forward-only unit = PF-PBME read-out of the CCT path (p2, Re, Im); harmonic identities (b2 = 0 and exact orbit means for
|m| <= 1, the certified lower bound); class and accuracy rules; registry."""
import math
from pathlib import Path
import numpy as np
from reviewer_pipeline import g12g, pf, seeds
from reviewer_pipeline.models import Tully


def test_orbit_unit_and_forward_unit():
    u = {"uid": "t", "kind": "Q", "P0": 10, "times": [150.0, 300.0], "h": 1.0, "B": 3, "master_seed": 1, "spawn_key": [9, 0, 7, 0, 0]}
    R, P, th, x0 = g12g.orbit_initial(u); B = 3; X0 = x0.reshape(6, 4, B); nc = pf.norm(g12g.N1S); T = [150.0, 300.0]
    lay = float(max(np.max(np.abs(X0[4] - R)), np.max(np.abs(X0[5] - P)), np.max(np.abs(X0[0] - X0[0, 0])), np.max(np.abs(X0[3] - X0[3, 0]))))
    rot = float(np.max(np.abs(X0[1, 1] + X0[2, 0])) + np.max(np.abs(X0[2, 1] - X0[1, 0])) + np.max(np.abs(X0[1, 2] + X0[1, 0])))  # quarter turn (S1, S2) -> (-S2, S1)
    d = g12g._unit_q(u); O = d["O"].reshape(2, len(g12g.QNAMES), 4, B)
    r = pf.run_batch_pf(Tully(), pf.ring(g12g.N1S, R, P, th + np.pi), T, 1.0, obs=g12g.q_observables())
    cons = float(max(np.max(np.abs(r[t][0] / nc - O[j, :, 2, :])) for j, t in enumerate(T)))
    f = g12g._unit_f(dict(u, kind="F", B=12)); Rf, Pf, thf = pf.draw(seeds.generator(u["spawn_key"], 1), 12, 10)
    rf = pf.run_batch_pf(Tully(), pf.ring(g12g.N1S, Rf, Pf, thf), T, 1.0, obs=g12g.q_observables(True))
    up = lambda o: 0.5 + (o[3] + o[4]) / nc
    fwd = float(max(max(np.max(np.abs(rf[t][0][0:3] / nc - f["obs"][j, 0:3])), np.max(np.abs(up(rf[t][0]) - f["obs"][j, 3]))) for j, t in enumerate(T)))
    trace_dO = float(max(np.max(np.abs(rf[t][1][5])) for t in T)); tr_val = float(max(np.max(np.abs(rf[t][0][5] / nc - 1.0)) for t in T))
    T7 = [42.875, 85.75]; f7 = g12g._unit_f(dict(u, kind="F", B=12, P0=70, times=T7)); R7, P7, th7 = pf.draw(seeds.generator(u["spawn_key"], 1), 12, 70)
    h7 = g12g.choose_h(T7, 1.0); r7 = pf.run_batch_pf(Tully(), pf.ring(g12g.N1S, R7, P7, th7), T7, h7, obs=g12g.q_observables())
    fwd7 = float(max(max(np.max(np.abs(r7[t][0][0:3] / nc - f7["obs"][j, 0:3])), np.max(np.abs(up(r7[t][0]) - f7["obs"][j, 3]))) for j, t in enumerate(T7)))
    assert lay < 1e-14 and rot < 1e-12 and cons < 1e-12 and fwd < 1e-12 and fwd7 < 1e-12 and abs(h7 - 1.0) > 1e-3, (lay, rot, cons, fwd, fwd7, h7)
    assert trace_dO == 0.0 and tr_val < 1e-12, (trace_dO, tr_val)
    return {"layout": lay, "quarter_turn": rot, "node2_vs_direct": cons, "forward_vs_cct_pbme": fwd, "forward_vs_cct_pbme_noninteger_h": fwd7, "h_noninteger": h7,
            "trace_correction_max": trace_dO}


def test_adiabatic_factor_derivatives():
    """A2: bx = b1/|b|, bz = b3/|b| (Tully) and their R-derivatives to third order (sympy-exact) against model values and finite differences."""
    g12g.q_observables(); from reviewer_pipeline import mapping
    m = Tully(); R = np.linspace(-12.0, 12.0, 97); Db = m.derivs(R[None, :])["b"][0]; nb = np.sqrt(Db[0] ** 2 + Db[2] ** 2)
    val = float(max(np.max(np.abs(mapping.PHI["bx"](R, 0) - Db[0] / nb)), np.max(np.abs(mapping.PHI["bz"](R, 0) - Db[2] / nb))))
    eps = 1e-4; fd = 0.0
    for nm in ("bx", "bz"):
        F = mapping.PHI[nm]
        for k in (1, 2, 3):
            num = (F(R + eps, k - 1) - F(R - eps, k - 1)) / (2 * eps); fd = max(fd, float(np.max(np.abs(num - F(R, k))) / max(1.0, float(np.max(np.abs(F(R, k)))))))
    unit = float(np.max(np.abs(mapping.PHI["bx"](R, 0) ** 2 + mapping.PHI["bz"](R, 0) ** 2 - 1.0)))
    assert val < 1e-12 and unit < 1e-12 and fd < 1e-6, (val, unit, fd)
    return {"value_vs_model": val, "unit_norm": unit, "fd_rel": fd}


def test_harmonic_identities():
    g = np.random.default_rng(5); N = 400; th0 = g.uniform(0, 2 * np.pi, N); thk = th0[None, :] + 0.5 * np.pi * np.arange(4)[:, None]
    a, b, c = g.normal(size=(3, N)); f1 = a + b * np.cos(thk) + c * np.sin(thk)
    e1 = float(max(np.max(np.abs(g12g.b2(f1))), np.max(np.abs(f1.mean(0) - a)), np.max(np.abs(0.5 * (f1[0] + f1[2]) - a))))
    dd = g.normal(size=N); f2 = f1 + dd * np.cos(2 * thk); e2 = float(np.max(np.abs(g12g.b2(f2) - dd * np.cos(2 * th0))))
    T = np.linspace(0, 2 * np.pi, 512, endpoint=False); ok = True
    for _ in range(200):                                   # certified bound: E_theta (u - u_ex)^2 >= E_theta0 b2^2 for any u
        Fm = g.normal(size=6) + 1j * g.normal(size=6); u = lambda t: np.real(sum(Fm[m] * np.exp(1j * m * t) for m in range(6)))
        uex = lambda t: np.real(sum(Fm[m] * np.exp(1j * m * t) for m in range(2)))
        lhs = np.mean((u(T) - uex(T)) ** 2); rhs = np.mean(g12g.b2(np.stack([u(T + 0.5 * np.pi * k) for k in range(4)])) ** 2); ok &= bool(lhs >= rhs - 1e-12)
    assert e1 < 1e-12 and e2 < 1e-12 and ok, (e1, e2, ok)
    return {"band_limited": e1, "m2_bin": e2, "lower_bound_200_random": ok}


def test_closure_class_and_accuracy_rules():
    g = np.random.default_rng(7); N = 800; boot = g.integers(0, N, (g12g.NBOOT, N)); X = g.normal(size=(4, N)) * 1e-2
    cls = {k: g12g.closure(A, Y, boot)["class"] for k, A, Y in (("same", X, X), ("reduced", X, 0.3 * X), ("increased", X, 3.0 * X), ("negligible", 1e-6 * X, 1e-6 * X))}
    Xs = X.copy(); Xs[:, 0] *= 300; cls["uncertified"] = g12g.closure(Xs, Xs, boot)["class"]
    assert cls == {"same": "inconclusive", "reduced": "reduced", "increased": "increased", "negligible": "negligible", "uncertified": "uncertified"}, cls
    cat = [g12g.category(*x) for x in ((-0.00242, 0.00072, 0.0), (-0.00885, 0.00142, 0.0), (0.00323, 0.00271, 0.0), (-0.01482, 0.00285, 0.0), (0.00016, 0.00017, 0.0))]
    assert cat == ["A", "B", "U", "B", "A"], cat
    V = np.stack([np.ones(50)] * 4) + g.normal(size=(1, 50)); g4, g2 = g12g.gains(V + 1e-3 * np.cos(np.arange(4))[:, None])
    assert g4 is not None and abs(g4 - 0.25) < 0.05 and abs(g2 - 0.5) < 0.05, (g4, g2)
    return {"classes": cls, "categories": cat, "gains_pure_nuclear": [g4, g2]}


def test_registry_g12g():
    import yaml
    root = Path(__file__).resolve().parents[3]; sc = yaml.safe_load((root / "configs" / "g12g.yaml").read_text())
    U = g12g.registry(sc); r = seeds.check_registry(U, int(sc["master_seed"])); kinds = {k: sum(u["kind"] == k for u in U) for k in ("Q", "Qref", "F")}
    assert not r["duplicates"], r["duplicates"][:3]; assert kinds == {"Q": 238, "Qref": 6, "F": 60}, kinds
    assert {u["spawn_key"][2] for u in U} == {7, 8}
    from reviewer_pipeline import g12f
    old = {tuple(u["spawn_key"]) for u in g12f.registry(yaml.safe_load((root / "configs" / "g12f.yaml").read_text()))}
    assert not old & {tuple(u["spawn_key"]) for u in U}
    cpu = sum(g12g.est_seconds(u) for u in U) / 3600; gb = max(g12g.unit_gb(u) for u in U)
    return {"units": len(U), "kinds": kinds, "cpu_h": round(cpu, 1), "max_unit_gb": round(gb, 3)}


def test_single_algorithm_rule():
    """Amendment A1, rule D4 on constructed numbers: source selection, category, comparison with the paper's PBME, spreads."""
    v = lambda eC, se, eP, lab: {"eC": eC, "cct_se": se, "eP": eP, "u_Q": 0.0, "label95": lab}
    cells = [{"P0": 30, "t": 1200.0, "obs": {"p2": v(-0.0068, 0.0016, -0.0032, "W"), "re_c12": v(-0.0032, 0.0018, -0.0075, "I"), "im_c12": v(0.001, 0.001, 0.001, "E")}},
             {"P0": 10, "t": 3000.0, "obs": {"p2": v(-0.010, 0.004, -0.006, "U"), "re_c12": v(0.0, 0.01, 0.0, "U"), "im_c12": v(0.0, 0.01, 0.0, "U")}}]
    TR = {(10, 3000.0): {"source": "G12-F", "eC": -0.00885, "se": 0.00142, "u_Q": 0.0, "label95": "U"}}
    EX = {(30, 1200.0, "p2"): {"eP_paper": -0.0305, "se_paper": 0.0009, "eC_ex": -0.0007}, (10, 3000.0, "p2"): {"eP_paper": -0.0405, "se_paper": 0.002, "eC_ex": -0.55}}
    out = g12g.single_algorithm(cells, TR, EX, {(30, 1200.0), (10, 3000.0)}); R = {(r["P0"], r["obs"]): r for r in out["rows"]}
    a, b = R[(30, "p2")], R[(10, "p2")]
    assert a["source"] == "G12-G" and a["category"] == "U" and a["improves_on_paper_pbme"] and abs(a["spread_pbme"] - 0.0273) < 1e-12 and abs(a["spread_cct"] - 0.0061) < 1e-12, a
    assert b["source"] == "G12-F" and b["eC_pf"] == -0.00885 and b["category"] == "B" and b["improves_on_paper_pbme"] and "spread_pbme" not in b, b
    assert out["summary"]["p2"]["cells"] == 2 and out["summary"]["p2"]["improves_on_paper_pbme"] == 2
    return {"rows": len(out["rows"]), "p2_summary": out["summary"]["p2"]}
