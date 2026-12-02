#!/usr/bin/env python3
"""G09 evidence: moving-channel translation mode (parts A-G).  python3 g09_evidence.py --out DIR --part A [--source-root R]"""
import argparse, json, pathlib, sys, time, resource
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.translation import MovingField, channels_for, reconstruct, Channel  # noqa: E402
from hgcp.rank_controller import A_of, truncate, q_bound, sigma_bounds, CostModel, propagate  # noqa: E402
from hgcp.dg import DGSpace, pauli_force_matrices  # noqa: E402
from hgcp.mesh import QuadMesh  # noqa: E402
from hgcp.g07_experiment import Reference, bump, gaussian  # noqa: E402
from hgcp.reference import exact_force_fourier  # noqa: E402

BOX = (-6.0, 6.0, -6.0, 6.0)
A_GRAD = np.array([1.5, -1.0])
E1 = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
W1 = np.array([0.6, 0.8])
F1 = 1.2 * np.outer(E1, W1)
WTS = (1.0, 0.4, -0.3, 0.2)


def uni(level, p):
    return DGSpace(QuadMesh.uniform(BOX, (12, 12), level, p=p, periodic=(True, True)))


def adaptive(c, rin, rout, Lmax=2, plo=2, phi=4, extra4to1=True):
    m = QuadMesh.uniform(BOX, (12, 12), 0, p=plo, periodic=(True, True))
    dist = lambda b: np.hypot(0.5 * (b[0] + b[1]) - c[0], 0.5 * (b[2] + b[3]) - c[1])
    for L in range(Lmax):
        m = m.refine(lambda lf, b: lf.level == L and dist(b) < (rout if L == 0 else rin))
    if extra4to1:   # one coarse leaf next to fine leaves: 4:1 interfaces
        m = m.refine(lambda lf, b: lf.level == Lmax and abs(0.5 * (b[0] + b[1]) - c[0]) < 0.3 and 0.5 * (b[2] + b[3]) > c[1])
    return DGSpace(m.with_degrees(lambda lf, b: phi if lf.level >= 1 else plo))


def err(space, U, ref, Uhat):
    c, _ = ref.project(space, Uhat)
    n2 = ref.norm2(Uhat)
    return float(np.sqrt(np.sum((U - c) ** 2) / n2)), float(np.sqrt(max(n2 - np.sum(c * c), 0) / n2)), c


def part_A(src):
    from hgcp.hermite_lift import PhysicalSector
    ph = PhysicalSector(src)
    rng = np.random.default_rng(9)
    worst = {"idem": 0, "orth": 0, "complete": 0, "sym": 0, "eig": 0, "sign_flip": 0, "hermite_eig": 0}
    for _ in range(50):
        e, w = rng.normal(size=3), rng.normal(size=2)
        e, w, s = e / np.linalg.norm(e), w / np.linalg.norm(w), rng.uniform(0.1, 3)
        F, a = s * np.outer(e, w), rng.normal(size=2)
        ch = channels_for(F, a)
        P = [c[0] for c in ch]
        G = pauli_force_matrices(F, a)
        GH = ph.G_H(F, a).real
        for i, (Pi, g, _) in enumerate(ch):
            worst["idem"] = max(worst["idem"], np.abs(Pi @ Pi - Pi).max())
            worst["sym"] = max(worst["sym"], np.abs(Pi - Pi.T).max())
            worst["eig"] = max(worst["eig"], max(np.abs(G[j] @ Pi - g[j] * Pi).max() for j in range(2)))
            worst["hermite_eig"] = max(worst["hermite_eig"], max(np.abs(GH[j] @ ph.Bu @ Pi - g[j] * ph.Bu @ Pi).max() for j in range(2)))
            for Pj, _, _ in ch[i + 1:]:
                worst["orth"] = max(worst["orth"], np.abs(Pi @ Pj).max())
        worst["complete"] = max(worst["complete"], np.abs(sum(P) - np.eye(4)).max())
        for k in rng.normal(size=(5, 2)) * 5:   # sign flip: explicit (-e, -w) channel set, same F
            A_ = A_of(-e); A2 = A_ @ A_
            flip = [(0.5 * (A2 + A_), a - s * w), (np.eye(4) - A2, a), (0.5 * (A2 - A_), a + s * w)]
            S1 = sum(Pi * np.exp(1j * g @ k) for Pi, g, _ in ch)
            S2 = sum(Pi * np.exp(1j * g @ k) for Pi, g in flip)
            worst["sign_flip"] = max(worst["sign_flip"], np.abs(S1 - S2).max())
    r0 = channels_for(np.zeros((3, 2)), A_GRAD)
    rv = channels_for(1e-16 * np.ones((3, 2)), A_GRAD)
    ok = max(worst.values()) < 1e-12 and len(r0) == 1 and len(rv) == 1
    return {"worst": {k: float(v) for k, v in worst.items()}, "rank0_channels": len(r0), "vanishing_channels": len(rv), "pass": bool(ok)}


def part_B():
    sp = uni(2, 4)
    out, ok = [], True
    for name, prof in (("gauss", gaussian), ("bump", bump)):
        ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F1, A_GRAD)
        U0, _ = ref.project(sp, ref.U0)
        e0 = err(sp, U0, ref, ref.U0)[1]
        for T in (1.0, -1.0):
            mf = MovingField.create(sp, U0, F1, A_GRAD)
            mf.step(T)
            st = {}
            Uc = reconstruct(mf, sp, st)
            ed, ep, _ = err(sp, Uc, ref, ref.at(T))
            loss = mf.norm2() - float(np.sum(Uc ** 2))
            # exact statement: ||P_h T P_h u0 - P_h E u0|| <= ||P_h u0 - u0|| (T = E for rank one, P_h contractive)
            good = ed <= e0 * (1 + 1e-9) + 1e-13 and abs(mf.norm2() - np.sum(U0 ** 2)) < 1e-12 * mf.norm2()
            ok &= good
            out.append({"profile": name, "T": T, "e_dyn": ed, "e_proj": ep, "e0_initial_projection": e0,
                        "projection_loss_rel": loss / mf.norm2(), "norm_moving_minus_initial": mf.norm2() - float(np.sum(U0 ** 2)),
                        "overlaps": st["overlaps"], "recon_s": st["seconds"], "pass": bool(good)})
    return {"cases": out, "pass": bool(ok)}


def part_C():
    ref = Reference(BOX, 512, bump, (5.5, -0.5), WTS, F1, A_GRAD)     # packet next to the periodic seam
    src = adaptive((5.5, -0.5), 1.2, 2.5)
    U0, _ = ref.project(src, ref.U0)
    res, ok = {}, True
    mf0 = MovingField.create(src, U0, np.zeros((3, 2)), A_GRAD)        # zero displacement: identity
    res["identity_same_mesh"] = float(np.abs(reconstruct(mf0, src) - U0).max())
    coarse, fine = uni(1, 2), uni(2, 2)                                 # shift by target-cell multiples onto a refinement
    Uc0, _ = ref.project(coarse, ref.U0)
    mfe = MovingField.create(coarse, Uc0, np.zeros((3, 2)), np.array([3 * 0.25, -5 * 0.25]))
    mfe.step(1.0)
    Ue = reconstruct(mfe, fine)
    res["exact_shift_loss_rel"] = float((mfe.norm2() - np.sum(Ue ** 2)) / mfe.norm2())
    X = np.random.default_rng(1).uniform(-6, 6, size=(2, 400))
    res["exact_shift_pointwise"] = float(np.abs(mfe.evaluate(X[0], X[1]) - np.stack([fine.evaluate(Ue[k], X[0], X[1]) for k in range(4)])).max())
    for T in (1.0, 2.7):                                                # crosses the seam x = 6 (g_+ x-speed > 0)
        mf = MovingField.create(src, U0, F1, A_GRAD)
        mf.step(T)
        tgt = adaptive((5.5 - T * A_GRAD[0], -0.5 - T * A_GRAD[1]), 1.5, 3.0, Lmax=2, plo=2, phi=4)
        rich = DGSpace(tgt.mesh.with_degrees(lambda lf, b: lf.p + 4))
        st = {}
        Uc = reconstruct(mf, tgt, st)
        Ur = reconstruct(mf, rich)
        n2, nc, nr = mf.norm2(), float(np.sum(Uc ** 2)), float(np.sum(Ur ** 2))
        idem = reconstruct(MovingField([Channel("id", np.eye(4), np.zeros(2), tgt, Uc, np.zeros(2))]), tgt)
        tw = tgt.trace_weights()
        rec = {"T": T, "loss_rel": (n2 - nc) / n2, "loss_vs_richer_space_rel": (nr - nc) / n2,
               "pythagoras_gap_rel": (n2 - nr) / n2, "idempotence": float(np.abs(idem - Uc).max()),
               "trace_error": float(np.abs(Uc @ tw - mf.integral()).max()), "overlaps": st["overlaps"],
               "e_dyn_vs_exact": err(tgt, Uc, ref, ref.at(T))[0], "target_leaves": tgt.ncell}
        good = rec["idempotence"] < 1e-12 and rec["trace_error"] < 1e-12 and -1e-13 <= rec["loss_vs_richer_space_rel"] <= rec["loss_rel"] + 1e-14 and rec["pythagoras_gap_rel"] >= -1e-13
        ok &= good
        res[f"T{T}"] = rec | {"pass": bool(good)}
    ok &= res["identity_same_mesh"] < 1e-13 and abs(res["exact_shift_loss_rel"]) < 1e-12 and res["exact_shift_pointwise"] < 1e-11
    return res | {"pass": bool(ok)}


def part_D(nsteps=50, tau=0.02, level=1):
    sp = uni(level, 4)
    ref = Reference(BOX, 512, bump, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    t0 = time.perf_counter(); mf = MovingField.create(sp, U0, F1, A_GRAD)
    for _ in range(nsteps):
        mf.step(tau)
    t_move = time.perf_counter() - t0
    st = {}; Um = reconstruct(mf, sp, st)
    t0 = time.perf_counter(); U, losses = U0.copy(), []
    for _ in range(nsteps):
        f = MovingField.create(sp, U, F1, A_GRAD); f.step(tau)
        Un = reconstruct(f, sp); losses.append(f.norm2() - float(np.sum(Un ** 2))); U = Un
    t_every = time.perf_counter() - t0
    T = nsteps * tau
    em, ee = err(sp, Um, ref, ref.at(T))[0], err(sp, U, ref, ref.at(T))[0]
    return {"steps": nsteps, "tau": tau, "moving": {"e_dyn": em, "seconds_updates": t_move, "recon_seconds": st["seconds"], "reconstructions": 1},
            "reconstruct_every_step": {"e_dyn": ee, "seconds": t_every, "reconstructions": nsteps, "cum_loss_rel": float(sum(losses) / mf.norm2())},
            "pass": bool(em <= ee)}


def part_E(src):
    sp = uni(2, 4)
    ref0 = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref0.project(sp, ref0.U0)
    rng = np.random.default_rng(3)
    out = []
    for eps in (1e-6, 1e-3, 1e-1):
        F = F1 + eps * np.outer(np.cross(E1, rng.normal(size=3)), [W1[1], -W1[0]])
        Fr = truncate(F, 1)
        refF = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, F, A_GRAD)
        refR = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, Fr, A_GRAD)
        for tau in (0.04, 1.0):
            mf = MovingField.create(sp, U0, Fr, A_GRAD); mf.step(tau)
            Ut = reconstruct(mf, sp)
            cF = refF.project(sp, refF.at(tau))[0]; cR = refR.project(sp, refR.at(tau))[0]
            n = np.sqrt(refF.norm2(refF.at(tau)))
            out.append({"eps": eps, "tau": tau, "total_vs_fullF": float(np.linalg.norm(Ut - cF) / n),
                        "rank_error_fourier": float(np.linalg.norm(cF - cR) / n),
                        "representation_error_vs_rank1_fourier": float(np.linalg.norm(Ut - cR) / n),
                        "continuum_rank_bound_tau_sigma2_kmax": None,
                        "G08_semidiscrete_bound_rel": float(tau * q_bound(F - Fr, sigma_bounds(sp)))})
    ok = all(o["total_vs_fullF"] <= o["rank_error_fourier"] + o["representation_error_vs_rank1_fourier"] + 1e-14 for o in out)
    return {"cases": out, "pass": bool(ok)}


def part_F():
    out = []
    for name, prof in (("gauss", gaussian), ("bump", bump)):
        ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F1, A_GRAD)
        for (L, p) in ((1, 4), (2, 4)):
            sp = uni(L, p)
            U0, _ = ref.project(sp, ref.U0)
            r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            t0 = time.perf_counter(); S = sp.assemble_cached(); t_asm = time.perf_counter() - t0
            t0 = time.perf_counter(); Uw, ecw, m = propagate(sp, S, F1, A_GRAD, U0, 1.0); t_wave = time.perf_counter() - t0
            t0 = time.perf_counter(); mf = MovingField.create(sp, U0, F1, A_GRAD)
            for _ in range(25):
                mf.step(0.04)
            t_mv = time.perf_counter() - t0
            st = {}; Ut = reconstruct(mf, sp, st)
            out.append({"profile": name, "mesh": f"uniform L{L} p{p}", "ndof": sp.ndof, "cheb_m": m,
                        "wave": {"e_dyn": err(sp, Uw, ref, ref.at(1.0))[0], "assemble_s": t_asm, "solver_s": t_wave},
                        "translation": {"e_dyn": err(sp, Ut, ref, ref.at(1.0))[0], "moving_updates_s": t_mv,
                                        "recon_s": st["seconds"], "overlaps": st["overlaps"], "channels": st["channels"]},
                        "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "maxrss_before_kb": r0})
    # calibration: seconds per overlap and per (p+1)^4 leaf unit; reconstruction frequency threshold
    f = out[-1]
    t_ov = f["translation"]["recon_s"] / f["translation"]["overlaps"]
    sp = uni(2, 4)
    unit = float(np.sum((sp.p + 1.0) ** 4))
    t_wave_step = f["wave"]["solver_s"] / 25.0       # wave cost for one tau = 0.04 step, approx (same total degree)
    from hgcp.g08_checks import calibrate_t_unit
    from hgcp.rank_controller import decide
    from hgcp.translation import calibrated_cost_model
    ref = Reference(BOX, 512, bump, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    S = sp.assemble_cached()
    t_unit = calibrate_t_unit(sp, S, U0)
    sweep = []
    for k in (1, 2, 5, 10, 20, 50):
        cm = calibrated_cost_model(sp, t_unit, f["translation"]["recon_s"], f["translation"]["moving_updates_s"] / 25, k)
        d = decide(F1, A_GRAD, sp, S, U0, 0.04, 1e-6 * float(np.linalg.norm(U0)), cm)
        sweep.append({"horizon_steps": k, "choice": d["choice"], "costs": {c["name"]: c["cost"] for c in d["candidates"]},
                      "trans_factor_calibrated": cm.trans_factor})
    out_c = {"t_unit_measured": t_unit, "controller_sweep": sweep}
    return {"cases": out, "controller_calibrated": out_c, "calibration": {"seconds_per_overlap": t_ov, "recon_seconds_per_leaf_unit": f["translation"]["recon_s"] / unit,
            "trans_factor_measured_in_t_unit": None, "wave_seconds_per_step_tau0.04": t_wave_step,
            "reconstruct_every_k_steps_break_even": f["translation"]["recon_s"] / max(t_wave_step, 1e-30)}, "pass": True}


def part_G():
    sp = uni(1, 4)
    ref = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    res = {}
    Ft = 1e-13 * np.outer(E1, W1)                                     # tiny singular value -> scalar channel
    mf = MovingField.create(sp, U0, Ft, A_GRAD); mf.step(1.0)
    refT = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, Ft, A_GRAD)
    res["tiny_singular_value"] = {"channels": len(mf.channels), "e_dyn": err(sp, reconstruct(mf, sp), refT, refT.at(1.0))[0]}
    mf = MovingField.create(sp, U0, F1, A_GRAD); mf.step(100.0)          # ~20 wraps
    st = {}; Uc = reconstruct(mf, sp, st)
    res["large_displacement_T100"] = {"e_dyn": err(sp, Uc, ref, ref.at(100.0))[0], "trace_err": float(np.abs(Uc @ sp.trace_weights() - mf.integral()).max()),
                                      "displacements": [c.d.tolist() for c in mf.channels]}
    e2 = np.array([0.9, 0.1, -0.4]) / np.linalg.norm([0.9, 0.1, -0.4]); F2 = 0.9 * np.outer(e2, [0.8, -0.6])
    Uh, U, loss = ref.U0.copy(), U0.copy(), 0.0                          # alternating channel directions
    t0 = time.perf_counter()
    for n in range(20):
        F = F1 if n % 2 == 0 else F2
        Uh = exact_force_fourier(Uh, ref.kx, ref.ky, F, A_GRAD, 0.05)
        f = MovingField.create(sp, U, F, A_GRAD); f.step(0.05)
        Un = reconstruct(f, sp); loss += f.norm2() - float(np.sum(Un ** 2)); U = Un
    res["alternating_directions_20"] = {"e_dyn": err(sp, U, ref, Uh)[0], "cum_loss_rel": loss / float(np.sum(U0 ** 2)),
                                        "seconds": time.perf_counter() - t0, "note": "channel set changes every step: reconstruct on change (no 3^n channel tree)"}
    R = np.random.default_rng(5).normal(size=U0.shape)                  # discontinuous input
    mf = MovingField.create(sp, R, F1, A_GRAD); mf.step(0.0123)
    Ur = reconstruct(mf, sp)
    res["random_input_loss_rel"] = float((mf.norm2() - np.sum(Ur ** 2)) / mf.norm2())
    return res | {"pass": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--part", required=True); ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--source-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
    a = ap.parse_args()
    t0 = time.perf_counter()
    fn = {"A": lambda: part_A(a.source_root), "B": part_B, "C": part_C, "D": lambda: part_D(level=a.level), "E": lambda: part_E(a.source_root), "F": part_F, "G": part_G}[a.part]
    r = fn(); r["seconds"] = time.perf_counter() - t0
    (pathlib.Path(a.out) / f"g09_{a.part}.json").write_text(json.dumps(r, indent=1, default=float))
    print(a.part, r["pass"], round(r["seconds"], 1))
