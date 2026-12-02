#!/usr/bin/env python3
"""G09 closure: end-to-end continuum certificate (part cert) and QCLE channel-persistence map (part map).
    python3 g09b_certificate.py --out DIR --part {cert,map}"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.translation import MovingField, reconstruct  # noqa: E402
from hgcp.rank_controller import truncate, A_of  # noqa: E402
from hgcp.continuum_certificate import rank_truncation_bound  # noqa: E402
from hgcp.g07_experiment import Reference, bump, gaussian  # noqa: E402
from g09_evidence import uni, BOX, A_GRAD, F1, E1, W1, WTS  # noqa: E402


def part_cert():
    sp = uni(1, 4)
    rng = np.random.default_rng(3)
    Fs = {"rank1": F1, "near1e-3": F1 + 1e-3 * np.outer(np.cross(E1, rng.normal(size=3)), [W1[1], -W1[0]]),
          "near1e-1": F1 + 1e-1 * np.outer(np.cross(E1, rng.normal(size=3)), [W1[1], -W1[0]]),
          "ci_noncommuting": np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]])}
    out, ok = [], True
    for prof_name, prof in (("gauss", gaussian), ("bump", bump)):
        for fname, F in Fs.items():
            Fr = truncate(F, 1)
            ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F, A_GRAD)
            Ps_u0, _ = ref.project(sp, ref.U0)
            n0 = np.sqrt(ref.norm2(ref.U0))
            e_init = np.sqrt(max(ref.norm2(ref.U0) - np.sum(Ps_u0 ** 2), 0))
            for tau in (0.04, 1.0):
                mf = MovingField.create(sp, Ps_u0, Fr, A_GRAD); mf.step(tau)
                Ut = reconstruct(mf, sp)
                loss = np.sqrt(max(mf.norm2() - np.sum(Ut ** 2), 0))
                Uh = ref.at(tau); c, _ = ref.project(sp, Uh)
                actual = np.sqrt(np.sum((Ut - c) ** 2) + max(ref.norm2(Uh) - np.sum(c * c), 0))
                rec = {"profile": prof_name, "force": fname, "tau": tau, "actual_rel": actual / n0,
                       "init_proj_rel": e_init / n0, "recon_loss_rel": loss / n0}
                for K in (10, 20, 40):
                    t0 = time.perf_counter()
                    b = rank_truncation_bound(sp, Ps_u0, F - Fr, tau, K)
                    rec[f"K{K}"] = {"rank_bound_rel": b["bound"] / n0, "captured": b["captured_fraction"],
                                    "end_to_end_rel": (e_init + b["bound"] + loss) / n0, "seconds": time.perf_counter() - t0}
                good = actual <= (e_init + rec["K40"]["rank_bound_rel"] * n0 + loss) * (1 + 1e-9)
                ok &= good
                out.append(rec | {"pass": bool(good)})
    return {"cases": out, "pass": bool(ok)}


def part_map(kappa=1.0, lam=0.8, alpha=0.5):
    """F(R) = dh/dR for h = kappa x sz + lam y exp(-alpha r^2) sx; singular values and channel-mixing rates."""
    def bvec(x, y):
        return np.array([lam * y * np.exp(-alpha * (x * x + y * y)), 0.0, kappa * x])

    def Fmat(x, y, h=1e-6):
        return np.stack([(bvec(x + h, y) - bvec(x - h, y)) / (2 * h), (bvec(x, y + h) - bvec(x, y - h)) / (2 * h)], 1)

    def Pplus(x, y):
        U, s, Wt = np.linalg.svd(Fmat(x, y)); A = A_of(U[:, 0]); return 0.5 * (A @ A + A), s
    rows = []
    for x in np.linspace(-3, 3, 13):
        for y in np.linspace(-3, 3, 13):
            P, s = Pplus(x, y)
            b = bvec(x, y)
            Om = np.zeros((4, 4)); bx, by, bz = b
            Om[1:, 1:] = 2 * np.array([[0, -bz, by], [bz, 0, -bx], [-by, bx, 0]])
            dPx = (Pplus(x + 1e-4, y)[0] - Pplus(x - 1e-4, y)[0]) / 2e-4
            dPy = (Pplus(x, y + 1e-4)[0] - Pplus(x, y - 1e-4)[0]) / 2e-4
            rows.append({"x": x, "y": y, "s1": s[0], "s2": s[1], "s2_over_s1": s[1] / max(s[0], 1e-300),
                         "comm_Omega_Pi": float(np.linalg.norm(Om @ P - P @ Om, 2)),
                         "grad_Pi": float(np.hypot(np.linalg.norm(dPx, 2), np.linalg.norm(dPy, 2)))})
    return {"model": {"kappa": kappa, "lambda": lam, "alpha": alpha}, "grid": rows, "pass": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--part", required=True)
    a = ap.parse_args(); t0 = time.perf_counter()
    r = {"cert": part_cert, "map": part_map}[a.part](); r["seconds"] = time.perf_counter() - t0
    (pathlib.Path(a.out) / f"g09b_{a.part}.json").write_text(json.dumps(r, indent=1, default=float))
    print(a.part, r["pass"], round(r["seconds"], 1))
