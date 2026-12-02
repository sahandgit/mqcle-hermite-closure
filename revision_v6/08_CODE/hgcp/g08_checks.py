"""G08 acceptance checks (dicts with recorded numbers; tests assert, evidence script records)."""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import expm

from .dg import DGSpace, ForceOperator, pauli_force_matrices
from .g06_checks import mesh_cases
from .mesh import QuadMesh
from .rank_controller import (A_of, CostModel, channel_projectors, channel_symbol, commutator_norms, decide,
                              numerical_rank, propagate, q_bound, sigma_bounds, svd_force, symbol_propagator,
                              translation_channels, truncate)

RNG = np.random.default_rng(20261112)


def force_family(seed=0):
    """Named 3x2 force matrices covering ranks 0, 1, 2, near-rank-1, degenerate and vanishing."""
    rng = np.random.default_rng(seed)
    u, w = rng.normal(size=3), rng.normal(size=2)
    f1 = rng.normal(size=3)
    return {"zero": np.zeros((3, 2)), "vanishing": 1e-16 * rng.normal(size=(3, 2)),
            "rank1": np.outer(u, w), "rank1_ci_parallel": np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.8]]),
            "near_rank1_1e-3": np.outer(u, w) + 1e-3 * np.outer(np.cross(u, f1), [w[1], -w[0]]),
            "near_rank1_1e-9": np.outer(u, w) + 1e-9 * np.outer(np.cross(u, f1), [w[1], -w[0]]),
            "near_rank1_1e-6": np.outer(u, w) + 1e-6 * np.outer(np.cross(u, f1), [w[1], -w[0]]),
            "ci": np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]]),
            "degenerate_ci": np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]),
            "generic": rng.normal(size=(3, 2))}


def check_identities(n_k=200):
    worst = {"A3": 0.0, "spec": 0.0, "comm_formula": 0.0, "comm_s1s2": 0.0, "proj": 0.0, "channels": 0.0}
    rank_ok, commute_ok = True, True
    for name, F in force_family().items():
        U, s, Wt = svd_force(F)
        r = numerical_rank(s)
        G = pauli_force_matrices(F, [0.3, -0.2])
        C = G[0] @ G[1] - G[1] @ G[0]
        cn = commutator_norms(F)[0]
        worst["comm_formula"] = max(worst["comm_formula"], abs(np.linalg.norm(C, 2) - cn))
        worst["comm_s1s2"] = max(worst["comm_s1s2"], abs(cn - s[0] * s[1]))
        commute_ok &= (r <= 1) == (cn <= 1e-12 * max(s[0] ** 2, 1e-300) + 1e-30)
        for _ in range(20):
            q = RNG.normal(size=3) * 3
            A = A_of(q)
            n = np.linalg.norm(q)
            worst["A3"] = max(worst["A3"], np.abs(A @ A @ A - n * n * A).max() / max(n ** 3, 1e-300))
            ev = np.sort(np.linalg.eigvalsh(A))
            worst["spec"] = max(worst["spec"], np.abs(ev - np.sort([-n, 0, 0, n])).max() / max(n, 1e-300))
        if r <= 1:
            P = [p for p, _ in translation_channels(F, [0.3, -0.2])]
            worst["proj"] = max(worst["proj"], np.abs(sum(P) - np.eye(4)).max(),
                                max(np.abs(p @ p - p).max() for p in P))
            for _ in range(n_k // 10):
                k, t = RNG.normal(size=2) * 20, RNG.uniform(0.01, 1.0)
                worst["channels"] = max(worst["channels"], np.abs(
                    channel_symbol(F, [0.3, -0.2], k, t) - symbol_propagator(F, [0.3, -0.2], k, t)).max())
        rank_ok &= r == {"zero": 0, "vanishing": 0, "rank1": 1, "rank1_ci_parallel": 1}.get(name, r)
    return {"worst": worst, "rank_classification_ok": bool(rank_ok), "commute_iff_rank_le_1": bool(commute_ok),
            "pass": bool(rank_ok and commute_ok and max(worst.values()) < 1e-12)}


def check_continuum_duhamel(n=4000):
    ratios = []
    for name, F in force_family(1).items():
        for r in (0, 1):
            Fr = truncate(F, r)
            for _ in range(n // 18):
                k, t = RNG.normal(size=2) * RNG.choice([0.1, 3.0, 50.0]), RNG.choice([1e-3, 0.04, 0.5, 2.0])
                diff = np.linalg.norm(symbol_propagator(F, [1.5, -1], k, t) - symbol_propagator(Fr, [1.5, -1], k, t), 2)
                bound = t * np.linalg.norm((F - Fr) @ k)
                ratios.append((diff, bound, t * max(np.linalg.norm(F @ k), np.linalg.norm(Fr @ k))))
    d, b, tq = np.array(ratios).T
    # closed-form roundoff grows like eps * t|q|; the slack is 1e-8 relative plus 1e-13 (1 + t|q|) absolute
    viol = int(np.sum(d > b * (1 + 1e-8) + 1e-13 * (1 + tq)))
    m = b > 1e-8
    small = m & (tq < 0.05)
    return {"cases": int(d.size), "violations": viol, "max_ratio": float(np.max(d[m] / b[m])),
            "min_ratio_scaled_time_lt_0.05": float(np.min(d[small] / b[small])) if small.any() else None,
            "median_ratio": float(np.median(d[m] / b[m])), "pass": viol == 0}


def check_dg_duhamel(tau=0.05):
    out, ok = [], True
    meshes = mesh_cases()
    for mname in ("hp_mixed", "periodic_hp", "h_4to1"):
        space = DGSpace(meshes[mname])
        S = space.assemble()
        sig = sigma_bounds(space)
        smooth = np.stack([space.project(lambda X, Y: np.exp(-((X - 0.1) ** 2 + (Y + 0.2) ** 2) / 0.18) * c)
                           for c in (1.0, 0.4, -0.3, 0.2)])
        for fname in ("rank1", "near_rank1_1e-3", "ci", "degenerate_ci", "generic"):
            F = force_family(2)[fname]
            for r in (0, 1):
                Fr = truncate(F, r)
                LF = ForceOperator.on_space(space, S, pauli_force_matrices(F, [1.5, -1])).matrix().toarray()
                LR = ForceOperator.on_space(space, S, pauli_force_matrices(Fr, [1.5, -1])).matrix().toarray()
                dL = LF - LR
                skew = max(np.abs(LF + LF.T).max() / np.abs(LF).max(), np.abs(LR + LR.T).max() / max(np.abs(LR).max(), 1e-300))
                E = expm(tau * LF) - expm(tau * LR)
                nE, ndL, qb = np.linalg.norm(E, 2), np.linalg.norm(dL, 2), q_bound(F - Fr, sig)
                st = {}
                for vname, v in (("random", RNG.normal(size=4 * space.ndof)), ("smooth", smooth.ravel())):
                    act = np.linalg.norm(E @ v)
                    bound = tau * np.linalg.norm(dL @ v) + 0.5 * tau * tau * qb * np.linalg.norm(LR @ v)
                    st[vname] = {"actual": float(act), "state_bound": float(bound),
                                 "op_bound": float(tau * qb * np.linalg.norm(v))}
                    ok &= act <= bound * (1 + 1e-9) + 1e-13
                exact_r1 = fname == "rank1" and r == 1
                good = (skew < 1e-13 and nE <= tau * ndL * (1 + 1e-9) + 1e-13 and ndL <= qb * (1 + 1e-12) + 1e-13
                        and (not exact_r1 or (np.abs(dL).max() < 1e-12 and nE < 1e-12)))
                ok &= good
                out.append({"mesh": mname, "force": fname, "r": r, "ndof": 4 * space.ndof, "skew": float(skew),
                            "norm_expdiff": float(nE), "tau_norm_dL": float(tau * ndL), "tau_qbound": float(tau * qb),
                            "state": st, "pass": bool(good)})
    return {"cases": out, "pass": bool(ok)}


def check_hermite_lift(source_root):
    from .hermite_lift import PhysicalSector
    ph = PhysicalSector(source_root)
    res = []
    for name in ("rank1", "rank1_ci_parallel", "ci", "generic"):
        F = force_family(3)[name]
        GH = ph.G_H(F, [0.3, -0.2]).real
        Gp = pauli_force_matrices(F, [0.3, -0.2])
        CH = GH[0] @ GH[1] - GH[1] @ GH[0]
        Cp = Gp[0] @ Gp[1] - Gp[1] @ Gp[0]
        res.append({"force": name, "rank": numerical_rank(svd_force(F)[1]),
                    "intertwining": float(np.abs(CH @ ph.Bu - ph.Bu @ Cp).max()),
                    "sector_commutator": float(np.linalg.norm(CH @ ph.Bu, 2)),
                    "full_11_commutator": float(np.linalg.norm(CH, 2))})
    ok = all(x["intertwining"] < 1e-12 and ((x["rank"] <= 1) == (x["sector_commutator"] < 1e-12)) for x in res)
    return {"cases": res, "pass": bool(ok)}


def controller_space(box=2.0, level=1, p=2):
    m = QuadMesh.uniform((-box, box, -box, box), (4, 4), level, p=p, periodic=(True, True))
    sp_ = DGSpace(m)
    v = np.stack([sp_.project(lambda X, Y: np.exp(-(X * X + Y * Y) / 0.5) * c) for c in (1.0, 0.4, -0.3, 0.2)])
    return sp_, sp_.assemble_cached(), v


def check_controller_cases():
    space, S, v = controller_space()
    nv = float(np.linalg.norm(v))
    a = np.array([1.5, -1.0])
    unit = CostModel(t_unit=1.0)
    fam = force_family(4)
    cases = {}

    def run(label, F, tau=0.04, budget=1e-6, cost=unit, prev="wave", mode="certify"):
        d = decide(F, a, space, S, v, tau, budget * nv, cost, prev=prev, mode=mode)
        cases[label] = {k: d[k] for k in ("rank", "choice", "reason", "rejected", "degenerate", "eta_cert_choice",
                                          "singular_values", "commutator", "applies_overhead")}
        cases[label]["candidates"] = [{k: c.get(k) for k in ("name", "eta_cert", "eta_pred", "cost", "admissible")}
                                      for c in d["candidates"]]
        return d
    cheap = CostModel(t_unit=1.0, trans_factor=0.01, switch_factor=0.0)
    exp = {}
    exp["rank0"] = run("rank0", fam["zero"], cost=cheap)["choice"] == "translate_r0"
    exp["vanishing"] = run("vanishing", fam["vanishing"], cost=cheap)["choice"] == "translate_r0"
    exp["rank1"] = run("rank1", fam["rank1"], cost=cheap)["choice"] == "translate_r1"
    exp["rank2_ci_coherent"] = run("rank2_ci_coherent", fam["ci"], cost=cheap)["choice"] == "wave"
    exp["degenerate"] = (run("degenerate", fam["degenerate_ci"], cost=cheap)["choice"] == "wave"
                         and cases["degenerate"]["degenerate"])
    d_small = run("near_rank1_admissible", fam["near_rank1_1e-6"], budget=1e-5, cost=cheap)
    exp["near_rank1_admissible"] = d_small["choice"] == "translate_r1"
    exp["near_rank1_over_budget"] = run("near_rank1_over_budget", fam["near_rank1_1e-3"], budget=1e-7,
                                        cost=cheap)["choice"] == "wave"
    exp["admissible_not_advantageous"] = (run("admissible_not_advantageous", fam["rank1"], tau=1e-3,
                                              cost=CostModel(t_unit=1.0, trans_factor=50.0))["reason"]
                                          == "reduced candidate admissible but not cheaper")
    exp["switch_cost_blocks"] = run("switch_cost_blocks", fam["rank1"], cost=CostModel(
        t_unit=1.0, trans_factor=0.5, switch_factor=1e4), prev="wave")["choice"] == "wave"
    exp["no_switch_needed"] = run("no_switch_needed", fam["rank1"], cost=CostModel(
        t_unit=1.0, trans_factor=0.5, switch_factor=1e4), prev="translate_r1")["choice"] == "translate_r1"
    # rollback: budget between first-order predictor and certified bound
    probe = decide(fam["near_rank1_1e-3"], a, space, S, v, 0.04, 1.0, cheap)
    c1 = next(c for c in probe["candidates"] if c["name"] == "translate_r1")
    mid = 0.5 * (c1["eta_pred"] + c1["eta_cert"]) / nv
    d_rb = run("rollback", fam["near_rank1_1e-3"], budget=mid, cost=cheap, mode="predict")
    exp["rollback"] = d_rb["choice"] == "wave" and d_rb["rejected"] is not None
    # actual one-step errors of the reduced candidates (emulated reduced dynamics) vs certified bounds
    act = {}
    for name in ("near_rank1_1e-3", "ci", "rank1"):
        F = fam[name]
        w_full, e_full, _ = propagate(space, S, F, a, v, 0.04)
        for r in (0, 1):
            w_r, e_r, _ = propagate(space, S, truncate(F, r), a, v, 0.04)
            dd = decide(F, a, space, S, v, 0.04, 1.0, cheap)
            cand = next(c for c in dd["candidates"] if c["name"] == f"translate_r{r}")
            act[f"{name}_r{r}"] = {"actual": float(np.linalg.norm(w_full - w_r)), "eta_cert": cand["eta_cert"],
                                   "eta_op": cand["eta_op"], "cheb_slack": e_full + e_r,
                                   "ok": bool(np.linalg.norm(w_full - w_r) <= cand["eta_cert"] + e_full + e_r)}
    exp["bounds_hold_on_emulated_steps"] = all(x["ok"] for x in act.values())
    return {"expectations": exp, "cases": cases, "emulated_errors": act, "ndof": space.ndof,
            "pass": bool(all(exp.values()))}


def calibrate_t_unit(space, S, v, n=20):
    op = ForceOperator.on_space(space, S, pauli_force_matrices(np.array([[0.0, 0.8], [0, 0], [1.0, 0]]), [1.5, -1]))
    op.apply(v)
    t0 = time.perf_counter()
    for _ in range(n):
        op.apply(v)
    return (time.perf_counter() - t0) / n / (op.ncomp * sum(Sj.nnz for Sj in op.S))


def controller_trace(space, S, v0, tau=0.04, budget_rel=1e-5, cost=None, mode="certify"):
    """Decision sequence along a force path; reduced steps emulated by L_{F_r} (G09 implements channels).
    Returns per-step records plus the pathwise check ||u_N - w_N|| <= sum eta_cert + Chebyshev tails."""
    a = np.array([1.5, -1.0])
    fam = force_family(5)
    path = ([("zero", fam["zero"])] * 4 + [("rank1", fam["rank1_ci_parallel"])] * 5 +
            [("near_rank1_1e-9", fam["near_rank1_1e-9"])] * 4 + [("near_rank1_1e-6", fam["near_rank1_1e-6"])] * 4 +
            [("near_rank1_1e-3", fam["near_rank1_1e-3"])] * 3 + [("ci", fam["ci"])] * 4 +
            [("degenerate_ci", fam["degenerate_ci"])] * 2)
    cost = cost or CostModel(t_unit=calibrate_t_unit(space, S, v0))
    u, w = v0.copy(), v0.copy()
    prev, recs, bound_sum = "wave", [], 0.0
    t_dec = t_step = 0.0
    for n, (name, F) in enumerate(path):
        d = decide(F, a, space, S, u, tau, budget_rel * float(np.linalg.norm(v0)) * tau, cost, prev=prev, mode=mode)
        t_dec += d["decision_seconds"]
        t0 = time.perf_counter()
        u_new, e_c, m = propagate(space, S, np.array(d["F_used"]), a, u, tau)
        t_step += time.perf_counter() - t0
        w, e_w, _ = propagate(space, S, F, a, w, tau)
        bound_sum += d["eta_cert_choice"] + e_c + e_w
        u = u_new
        prev = d["choice"]
        recs.append({"n": n, "force": name, "choice": d["choice"], "reason": d["reason"],
                     "rejected": d["rejected"] is not None, "eta_cert": d["eta_cert_choice"], "m": m,
                     "s": d["singular_values"], "decision_s": d["decision_seconds"],
                     "applies_overhead": d["applies_overhead"]})
    dev = float(np.linalg.norm(u - w))
    return {"steps": recs, "deviation_vs_always_wave": dev, "sum_certified": bound_sum,
            "pass": bool(dev <= bound_sum * (1 + 1e-9) + 1e-14), "t_unit": cost.t_unit,
            "decision_seconds_total": t_dec, "step_seconds_total": t_step,
            "choices": {c: sum(r["choice"] == c for r in recs) for c in ("wave", "translate_r0", "translate_r1")},
            "rejections": sum(r["rejected"] for r in recs)}
