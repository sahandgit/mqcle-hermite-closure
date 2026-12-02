#!/usr/bin/env python3
"""G09-O gate O0: (a) reduced C^dagger = z-space C^dagger on random polynomials (sympy); (b) end-to-end CCT correction
from jets = the same integral with every third derivative taken by central finite differences of the reduced PBME flow;
(c) trace correction pathwise zero.  Usage: g09o_O0.py RUN_DIR"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from hgcp.g09o_cct import Model, ObsEval, OBS, OBS_NAMES, mc_nodes, run_cct, panels_for  # noqa: E402


def check_a(model, rng):
    z = sp.symbols("z1:5")
    R, P = sp.symbols("R P")
    s = [sum(v * v for v in z) / 4, (z[0] * z[1] + z[2] * z[3]) / 2, (z[0] * z[3] - z[2] * z[1]) / 2,
         (z[0] ** 2 + z[2] ** 2 - z[1] ** 2 - z[3] ** 2) / 4]
    sv = sp.symbols("s0 sx sy sz")
    mono = [sv[i] ** a * sv[j] ** b for i in range(4) for j in range(i, 4) for a in range(2) for b in range(3) if a + b <= 3]
    coef = rng.normal(size=(len(mono), 3))
    U = sum(c[0] * m_ * (1 + c[1] * P + c[2] * P ** 2) * (1 + 0.3 * R) for c, m_ in zip(coef, mono))
    mu = model.mu0 * np.eye(2) + model.mu[2] * np.diag([1, -1]) + model.mu[0] * np.array([[0, 1], [1, 0]])
    c = np.kron(np.eye(2), mu)                         # z-order (r1, r2, p1, p2): blockdiag(mu, mu)
    Uz = U.subs(dict(zip(sv, s)))
    Cz = sp.Rational(1, 4) * sum(float(c[i, k]) * sp.diff(Uz, z[i], z[k], P) for i in range(4) for k in range(4) if c[i, k])
    Q = [[sum(float(model.Gam[a, b, e]) * sv[e] for e in range(4)) for b in range(4)] for a in range(4)]
    Cr = sp.Rational(1, 4) * sp.diff(sp.Rational(1, 4) * sum(Q[a][b] * sp.diff(U, sv[a], sv[b]) for a in range(4) for b in range(4))
                                     + sp.Rational(1, 2) * sum(float(model.tau[a]) * sp.diff(U, sv[a]) for a in range(4)), P)
    Cr = Cr.subs(dict(zip(sv, s)))
    fz, fr = sp.lambdify(list(z) + [R, P], Cz, "numpy"), sp.lambdify(list(z) + [R, P], Cr, "numpy")
    pts = rng.normal(size=(50, 6))
    a, b = np.array([fz(*p) for p in pts]), np.array([fr(*p) for p in pts])
    return float(np.max(np.abs(a - b)) / np.max(np.abs(a)))


def flow(model, y, T, dt):
    n = int(round(T / dt))
    h = T / n
    for _ in range(n):
        k1 = model.f(y); k2 = model.f(y + 0.5 * h * k1); k3 = model.f(y + 0.5 * h * k2); k4 = model.f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def check_b(model, rng, t=0.8, ntraj=4, hfd=2e-3, dt=1e-3):
    y0, _ = mc_nodes(ntraj, rng)
    res, info = run_cct(model, y0, [t], dt, hmax=0.4, ngl=8)
    nodes, nw = info["nodes"], info["weights"]
    out = {}
    for io, (ps, Bs) in enumerate(OBS):
        if ps == "psi0" and Bs == "1":
            continue
        out[OBS_NAMES[io]] = {"jets": res[t]["dO"][io].tolist(), "fd": []}
    for n in range(ntraj):
        dfd = np.zeros(len(OBS))
        for s, ws in zip(nodes, nw):
            ys = flow(model, y0[:, n:n + 1], s, dt)[:, 0]
            pts, wts, keys = [], [], []
            E = np.eye(6)
            for a in range(4):
                for b in range(a, 4):
                    for sa in (1, -1):
                        for sb in (1, -1):
                            for sP in (1, -1):
                                pts.append(ys + hfd * (sa * E[a] + sb * E[b]) + hfd * sP * E[5])
                                wts.append(sa * sb * sP / (8 * hfd ** 3) * (1 if a == b else 2))
                                keys.append((a, b))
                for sa in (1, -1):
                    for sP in (1, -1):
                        pts.append(ys + hfd * sa * E[a] + hfd * sP * E[5])
                        wts.append(sa * sP / (4 * hfd ** 2))
                        keys.append((a, -1))
            Y = flow(model, np.array(pts).T, t - s, dt)
            Qs = np.einsum("abe,e->ab", model.Gam, ys[0:4])
            for io, (ps, Bs) in enumerate(OBS):
                Ov = ObsEval(ps, Bs, Y).value
                third, first = 0.0, 0.0
                for (a, b), wv, ov in zip(keys, wts, Ov):
                    if b >= 0:
                        third += Qs[a, b] * wv * ov
                    else:
                        first += model.tau[a] * wv * ov
                dfd[io] += ws * 0.25 * (0.25 * third + 0.5 * first)
        for io, k in enumerate(OBS_NAMES):
            if k in out:
                out[k]["fd"].append(float(dfd[io]))
    rel = max(abs(a - b) / max(abs(b), 1e-3) for v in out.values() for a, b in zip(v["jets"], v["fd"]))
    return out, float(rel)


def main():
    rd = sys.argv[1]
    t0 = time.time()
    rng = np.random.default_rng(20261115)
    model = Model()
    ea = check_a(model, rng)
    det_b, eb = check_b(model, rng)
    y0, _ = mc_nodes(2000, rng)
    res, _ = run_cct(model, y0, [0.4, 1.6], 0.01, hmax=0.4, ngl=8)
    ec = max(float(np.abs(res[t]["dO"][OBS_NAMES.index("psi0*1")]).max()) for t in res)
    out = {"a_reduced_vs_z_rel": ea, "b_jets_vs_fd_rel": eb, "b_detail": det_b, "c_trace_max_abs": ec,
           "gates": {"O0a": ea <= 1e-11, "O0b": eb <= 1e-5, "O0c": ec <= 1e-12},
           "seconds": round(time.time() - t0, 2), "python": platform.python_version(), "numpy": np.__version__,
           "sympy": sp.__version__}
    Path(rd, "g09o_O0.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("a_reduced_vs_z_rel", "b_jets_vs_fd_rel", "c_trace_max_abs", "gates", "seconds")}))


if __name__ == "__main__":
    main()
