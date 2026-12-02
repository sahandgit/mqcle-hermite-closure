r"""G09-L M2: numerical experiment for one packet lattice, or the lattice-independent references (definitions and gates:
S20261114-05_RUNBOOK.md).
  --lattice P3|P5|P7|P9|R60|R50 : HCPCT (11-field), Reference B (4-field packet Galerkin), C3 (projected PBME, same basis),
                                   trace-constrained variant, errors against Reference A (Parseval on two k-grids and P-space
                                   FFT route), best approximation, norms, eps_phys, equivalence, spectra.
  --lattice REF                  : Reference A quality (closed form vs batched expm), C1 complete PBME (S_sym and D_G
                                   readouts), C2 projected PBME exact in Fourier.
Usage: g09l_M2.py RUN_DIR --src SOURCE_ROOT --lattice NAME
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from hgcp.g09g_sector import Sector  # noqa: E402
from hgcp.g09k_hcdc import even_modes, moments_wick  # noqa: E402
from hgcp.g09l_hcpct import (A_SCAL, LATTICES, SIGMA, T_SET, SkewProp, A_u, centers, force_ops, gauss_overlap,  # noqa: E402
                             kgrid, packet_eval, packet_ft, packet_mats, u_exact_closed)

U0VEC = np.array([1.0, 0.0, 0.0, 1.0])
FIELDS = {"rho11": np.array([0.5, 0, 0, 0.5]), "rho22": np.array([0.5, 0, 0, -0.5]),
          "rho12": np.array([0, 0.5, -0.5j, 0])}            # rho_12 = (u_x - i u_y)/2
CH = 20000


def u0hat(k):
    return np.exp(-0.5 * SIGMA ** 2 * np.sum(k * k, 1))[:, None] * U0VEC[None]


def generators(sec):
    m2, m4 = even_modes(2), even_modes(4)
    GPB, GEX, _, _ = force_ops(m2, m4)
    i2 = [m4.index(n) for n in m2]
    H = np.array([(GPB[j] + GEX[j])[i2] - A_SCAL[j] * np.eye(11) for j in range(2)])       # HCPCT (exact Hermite)
    Hp = np.array([GPB[j][i2] - A_SCAL[j] * np.eye(11) for j in range(2)])                 # projected PBME
    Au = np.array([A_u(j) for j in range(2)])
    At = np.array([sec.DuG @ Hp[j] @ sec.Bu for j in range(2)])
    inv = max(float(np.abs(Hp[j] @ sec.Bu - sec.Bu @ At[j]).max()) for j in range(2))
    return H, Hp, Au, At, inv


def err_parseval(K, dk, C, w, t, coefs):
    """coefs: dict name -> (N, 4) packet coefficients (u components).  Returns relative L2 errors (total, per field),
    exact norm, and integrated diagnostics."""
    k, _ = kgrid(K, dk)
    Ct = C - t * A_SCAL
    acc = {n: 0.0 for n in coefs}
    accf = {n: {f: 0.0 for f in FIELDS} for n in coefs}
    nrm = 0.0
    for s in range(0, len(k), CH):
        kk = k[s:s + CH]
        ue = u_exact_closed(kk, t, u0hat(kk))
        nrm += float(np.sum(np.abs(ue) ** 2))
        Ps = packet_ft(kk, Ct, w)
        for n, Uc in coefs.items():
            d = Ps @ Uc - ue
            acc[n] += float(np.sum(np.abs(d) ** 2))
            for f, v in FIELDS.items():
                accf[n][f] += float(np.sum(np.abs(d @ v) ** 2))
    return ({n: math.sqrt(acc[n] / nrm) for n in coefs}, {n: {f: math.sqrt(accf[n][f] / nrm) for f in FIELDS}
                                                          for n in coefs}, nrm * dk * dk / (2 * math.pi) ** 2)


def err_pspace(K, dk, C, w, t, Uc, box=10.0):
    k, x = kgrid(K, dk)
    N = len(x)
    ue = u_exact_closed(k, t, u0hat(k)).reshape(N, N, 4)
    dP = 2 * math.pi / (N * dk)
    m = np.arange(N)
    Pm = np.where(m < N / 2, m, m - N) * dP
    sel = np.abs(Pm) <= box
    PX, PY = np.meshgrid(Pm[sel], Pm[sel], indexing="ij")
    ph = np.exp(-1j * K * (PX + PY))
    uP = np.stack([(np.fft.ifft2(ue[:, :, c]) * N * N)[np.ix_(sel, sel)] * ph for c in range(4)], -1)
    uP *= dk * dk / (2 * math.pi) ** 2
    P = np.stack([PX.ravel(), PY.ravel()], 1)
    uh = packet_eval(P, C - t * A_SCAL, w) @ Uc
    d = uh - uP.reshape(-1, 4)
    return math.sqrt(float(np.sum(np.abs(d) ** 2)) / float(np.sum(np.abs(uP) ** 2))), float(np.abs(uP.imag).max())


def best_approx(K, dk, C, w, t, M):
    k, _ = kgrid(K, dk)
    Ct = C - t * A_SCAL
    b = np.zeros((len(C), 4), complex)
    for s in range(0, len(k), CH):
        kk = k[s:s + CH]
        b += packet_ft(kk, Ct, w).conj().T @ u_exact_closed(kk, t, u0hat(kk))
    b *= dk * dk / (2 * math.pi) ** 2
    V = np.linalg.solve(M, b.real)
    e, _, _ = err_parseval(K, dk, C, w, t, {"best": V})
    return e["best"], float(np.abs(b.imag).max())


def run_lattice(name, sec, R):
    nb, h, w = LATTICES[name]
    C = centers(nb, h)
    N = len(C)
    M, D = packet_mats(C, w)
    H, Hp, Au, At, inv = generators(sec)
    R.update({"lattice": name, "nb": nb, "h": h, "w": w, "n_packets": N, "cond_M": float(np.linalg.cond(M)),
              "projected_PBME_invariance_residual": inv})
    s_int = 2 * math.sqrt(math.pi) * w                        # integral of each packet
    if abs(w - SIGMA) < 1e-15:
        U0 = np.zeros((N, 4))
        U0[np.argmin(np.sum(C * C, 1))] = U0VEC / (2 * math.sqrt(math.pi) * SIGMA)
        R["init"] = "exact single packet"
    else:
        U0 = np.outer(np.linalg.solve(M, gauss_overlap(C, w, SIGMA)), U0VEC)
        R["init"] = "L2 projection"
    q0 = U0 @ sec.Bu.T
    t0 = time.perf_counter()
    p4 = SkewProp(M, D, Au, None)
    p11 = SkewProp(M, D, H, sec.G)
    R["setup_s"] = time.perf_counter() - t0
    Mt4, Mt11 = np.kron(M, np.eye(4)), np.kron(M, sec.G)
    A4 = np.linalg.solve(Mt4, p4.K)
    KC3 = sum(np.kron(D[j], At[j]) for j in range(2))
    A3 = np.linalg.solve(Mt4, KC3)
    s = np.kron(np.full(N, s_int), np.array([1.0, 0, 0, 0]))
    Mis = np.linalg.solve(Mt4, s)
    Atr = A4 - np.outer(Mis, s @ A4) / (s @ Mis)              # M-orthogonal projection keeping int u0 fixed
    ev4, ev11 = np.linalg.eigvals(A4), np.linalg.eigvals(np.linalg.solve(np.kron(M, np.eye(11)), p11.K))
    R["stability"] = {"K4_skew_rel": float(np.abs(p4.K + p4.K.T).max() / np.abs(p4.K).max()),
                      "IxG_K11_skew_rel": float(np.abs((np.kron(np.eye(N), sec.G) @ p11.K)
                                                       + (np.kron(np.eye(N), sec.G) @ p11.K).T).max()
                                                / np.abs(np.kron(np.eye(N), sec.G) @ p11.K).max()),
                      "eig_re_rel_4": float(np.abs(ev4.real).max() / np.abs(ev4).max()),
                      "eig_re_rel_11": float(np.abs(ev11.real).max() / np.abs(ev11).max())}
    n4 = lambda U: float(U @ Mt4 @ U)  # noqa: E731
    n11 = lambda q: float(q @ Mt11 @ q)  # noqa: E731
    U0f, q0f = U0.ravel(), q0.ravel()
    rows, nd4, nd11, epsg, epsw, eqv = [], 0.0, 0.0, 0.0, 0.0, 0.0
    for t in list(T_SET) + [100.0]:
        U4 = p4(U0f, t)
        q = p11(q0f, t)
        nd4, nd11 = max(nd4, abs(n4(U4) - n4(U0f)) / n4(U0f)), max(nd11, abs(n11(q) - n11(q0f)) / n11(q0f))
        c = q.reshape(N, 11).T
        epsg, epsw = max(epsg, sec.eps_phys(c, "G")), max(epsw, sec.eps_phys(c, "W"))
        eqv = max(eqv, math.sqrt(n11(q - (U4.reshape(N, 4) @ sec.Bu.T).ravel()) / n11(q)))
        if t > 1.0:
            continue
        UG, UW = (sec.DuG @ c).T, (sec.DuW @ c).T                # HCPCT readouts (N, 4)
        UB = U4.reshape(N, 4)
        UC3 = (expm(t * A3) @ U0f).reshape(N, 4)
        Utr = expm(t * Atr) @ U0f
        e, ef, nrm = err_parseval(14.0, 0.07, C, w, t, {"hcpct_DG": UG, "hcpct_DW": UW, "refB": UB, "C3": UC3,
                                                         "trace_constrained": Utr.reshape(N, 4)})
        e2, _, nrm2 = err_parseval(18.0, 0.05, C, w, t, {"hcpct_DG": UG})
        eP, imP = err_pspace(14.0, 0.07, C, w, t, UG)
        eb, imb = best_approx(14.0, 0.07, C, w, t, M)
        tr = lambda U: float(s_int * U[:, 0].sum())  # noqa: E731
        rows.append({"t": t, "e": e, "e_fields": ef, "exact_norm2": nrm, "exact_norm2_refined": nrm2,
                     "e_refined_grid": e2["hcpct_DG"], "e_pspace": eP, "pspace_imag_max": imP,
                     "e_best_approx": eb, "best_approx_imag_max": imb, "galerkin_over_best": e["hcpct_DG"] / eb,
                     "hcpct_minus_C3_rel": math.sqrt(float(np.sum((UG - UC3) * (M @ (UG - UC3))))
                                                     / float(np.sum(UG * (M @ UG)))),
                     "trace": tr(UG), "trace_drift": tr(UG) - tr(U0), "trace_C3": tr(UC3),
                     "trace_constrained": tr(Utr.reshape(N, 4)),
                     "norm_drift_constrained": (n4(Utr) - n4(U0f)) / n4(U0f),
                     "pop1": float(s_int * (UG[:, 0] + UG[:, 3]).sum() / 2), "pop2": float(s_int * (UG[:, 0] - UG[:, 3]).sum() / 2),
                     "coh_re": float(s_int * UG[:, 1].sum() / 2), "coh_im": float(-s_int * UG[:, 2].sum() / 2)})
    R["rows"] = rows
    R["norm_drift_4"], R["norm_drift_11"] = nd4, nd11
    R["eps_phys_G"], R["eps_phys_W"], R["equivalence_rel"] = epsg, epsw, eqv
    R["init_trace"] = float(s_int * U0[:, 0].sum())
    R["init_proj_err"] = err_parseval(14.0, 0.07, C, w, 0.0, {"i": U0})[0]["i"]


def run_ref(sec, src, R):
    from hgcp.g09h_fiber import Fiber
    fib = Fiber(src)
    H, Hp, Au, At, inv = generators(sec)
    rng = np.random.default_rng(5)
    ks = rng.uniform(-6, 6, size=(200, 2))
    cf = 0.0
    for t in T_SET:
        Gk = np.einsum("kj,jab->kab", ks, Au + A_SCAL[:, None, None] * np.eye(4)[None])
        ue = np.einsum("kab,kb->ka", expm(1j * t * Gk), u0hat(ks))
        cf = max(cf, float(np.abs(ue - u_exact_closed(ks, t, u0hat(ks))).max()))
    R["closed_form_vs_expm"] = cf
    R["projected_PBME_invariance_residual"] = inv
    R["norm_u0_analytic"] = 2 / (4 * math.pi * SIGMA ** 2)
    k, _ = kgrid(14.0, 0.07)
    dk = 0.07
    rows = []
    m2 = even_modes(2)
    for t in T_SET:
        acc = {"C1_sym": 0.0, "C1_DG": 0.0, "C1_DW": 0.0, "C2": 0.0}
        nrm = 0.0
        for s in range(0, len(k), CH):
            kk = k[s:s + CH]
            ue = u_exact_closed(kk, t, u0hat(kk))
            nrm += float(np.sum(np.abs(ue) ** 2))
            g = moments_wick(kk, np.full(len(kk), t), m2, sigma=SIGMA) * np.exp(1j * t * (kk @ A_SCAL))[:, None]
            for n, Mr in (("C1_sym", fib.S_sym), ("C1_DG", sec.DuG), ("C1_DW", sec.DuW)):
                acc[n] += float(np.sum(np.abs(g @ Mr.T - ue) ** 2))
            Gk = np.einsum("kj,jab->kab", kk, At)
            uc2 = np.einsum("kab,kb->ka", expm(1j * t * Gk), u0hat(kk)) * np.exp(1j * t * (kk @ A_SCAL))[:, None]
            acc["C2"] += float(np.sum(np.abs(uc2 - ue) ** 2))
        rows.append({"t": t, "e": {n: math.sqrt(v / nrm) for n, v in acc.items()},
                     "exact_norm2": nrm * dk * dk / (2 * math.pi) ** 2})
    R["rows"] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--lattice", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sec = Sector(a.src)
    R = {"spec": "G09-L M2", "host": platform.node(), "numpy": np.__version__, "scipy": scipy.__version__}
    if a.lattice == "REF":
        run_ref(sec, a.src, R)
    else:
        run_lattice(a.lattice, sec, R)
    R["elapsed_s"] = time.perf_counter() - t0
    (run / f"g09l_M2_{a.lattice}.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if not isinstance(v, (list, dict))}))


if __name__ == "__main__":
    main()
