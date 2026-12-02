r"""G09-J Task 3 helpers: exact frozen-R QCLE states on the FFT grid and their low-rank structure.

States u_c(P, t), c in {0, x, y, z}, rho_W = (u_0 I + u.sigma)/2, are the exact frozen-R Fourier solutions of the G09-H
construction: u^(k, t) = exp(t M(k)) u^(k, 0) with the two-sided propagator of `g09j_prop`, returned to P space with
the continuous-FT convention of `g09h_fiber.to_P`.  Definitions (regimes, families, grid, metrics) follow
`S20261114-03_RUNBOOK.md`, Task 3.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import eigvalsh
from scipy.linalg.blas import dsyrk

from .g09j_prop import two_sided_apply

__all__ = ["KAP", "LAM", "X0", "Y0", "TILT", "T_END", "THETA", "TAUS", "REGIMES", "FAMILIES", "EPS_LIST", "TIMES",
           "regime", "family", "grid_for", "initial_hat", "propagate", "to_P", "spectra", "ranks_from", "dense_dims",
           "analyse", "adapted_polar"]

KAP, LAM, X0, Y0 = 0.6, 0.4, 0.3, -0.2
TILT = (0.10, 0.05)
T_END = 6.0
THETA = math.pi / 5
TAUS = (1e-2, 1e-3, 1e-4)
REGIMES = ("R1a", "R1r", "C2", "NC")
FAMILIES = ("gauss", "bump", "narrow", "osc")
EPS_LIST = (1.0, 0.5, 0.25, 0.125, 0.0625)
TIMES = (0.0, 1.5, 3.0, 4.5, 6.0)


def regime(name):
    """(b, F (3x2, columns f_1, f_2), c (scalar forces)) at the frozen point R = (x0, y0)."""
    b = np.array([LAM * Y0, 0.0, KAP * X0])
    if name == "R1a":
        F = np.array([[0.0, 0.0], [0.0, 0.0], [KAP, 0.0]])
        c = np.array([0.10, 0.0])
    elif name == "R1r":
        d = np.array([math.cos(THETA), math.sin(THETA)])
        F = np.zeros((3, 2))
        F[2] = KAP * d
        c = 0.10 * d
    elif name == "C2":
        F = np.array([[0.0, 0.0], [0.0, 0.0], [KAP, LAM]])
        c = np.array(TILT)
    elif name == "NC":
        F = np.array([[0.0, LAM], [0.0, 0.0], [KAP, 0.0]])
        c = np.array(TILT)
    else:
        raise ValueError(name)
    return b, F, c


def family(name, eps):
    if name == "gauss":
        return {"shape": "gauss", "sigma": eps, "centre": (0.0, 0.0), "k0": (0.0, 0.0), "phase": 0.0,
                "w": (1.0, 0.0, 0.0, 1.0)}
    if name == "bump":
        return {"shape": "bump", "sigma": eps, "R": eps / 0.35, "centre": (0.0, 0.0), "k0": (0.0, 0.0), "phase": 0.0,
                "w": (1.0, 0.6, -0.2, 0.8)}
    if name == "narrow":
        return {"shape": "gauss", "sigma": eps / 2, "centre": (0.5, -0.3), "k0": (0.0, 0.0), "phase": 0.0,
                "w": (1.0, 0.6, 0.0, 0.8)}
    if name == "osc":
        return {"shape": "osc", "sigma": eps, "centre": (0.0, 0.0), "k0": (1.5 / eps, -1.0 / eps), "phase": 0.3,
                "w": (1.0, 0.0, 0.0, 1.0)}
    raise ValueError(name)


def grid_for(fam, T=T_END, refine=1):
    s = fam["sigma"]
    k0 = float(np.hypot(*fam["k0"]))
    c = float(np.hypot(*fam["centre"]))
    reach = max(KAP, LAM) * T + 0.3 * T + 6 * s + c + 0.5
    L = float(math.ceil(reach))
    h = min(s / 4, math.pi / (k0 + 9 / s)) / refine
    N = next_fast_len(int(math.ceil(2 * L / h)))
    while N % 2:
        N = next_fast_len(N + 1)
    return N, L


def _axes(N, L):
    dP = 2 * L / N
    P = -L + dP * np.arange(N)
    k = 2 * np.pi * np.fft.fftfreq(N, d=dP)
    return P, k, dP


def initial_hat(fam, N, L):
    """Scalar profile transform f^(k) = int e^{-i k.P} f(P) dP on the fft-ordered grid (N, N)."""
    P, k, dP = _axes(N, L)
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    s = fam["sigma"]
    c1, c2 = fam["centre"]
    if fam["shape"] in ("gauss", "osc"):
        def g(q1, q2):
            return 2 * np.pi * s * s * np.exp(-0.5 * s * s * (q1 * q1 + q2 * q2) - 1j * (q1 * c1 + q2 * c2))
        if fam["shape"] == "gauss":
            return g(K1, K2)
        a1, a2 = fam["k0"]
        ph = fam["phase"]
        return 0.5 * np.exp(1j * ph) * g(K1 - a1, K2 - a2) + 0.5 * np.exp(-1j * ph) * g(K1 + a1, K2 + a2)
    if fam["shape"] == "bump":
        X, Y = np.meshgrid(P - c1, P - c2, indexing="ij")
        r2 = X * X + Y * Y
        R2 = fam["R"] ** 2
        m = r2 < R2 * (1.0 - 1e-12)
        q = np.where(m, 1.0 - r2 / R2, 1.0)
        f = np.where(m, np.exp(-r2 / (2 * s * s) + 1.0 - 1.0 / q), 0.0)
        return dP * dP * np.exp(1j * L * (K1 + K2)) * fft2(f)
    raise ValueError(fam["shape"])


def propagate(b, F, c, fhat, w, t, N, L, chunk=1 << 18):
    """u^(k, t) for u^(k, 0) = fhat(k) w; returns (N, N, 4) complex."""
    _, k, _ = _axes(N, L)
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    kv = np.stack([K1.ravel(), K2.ravel()], axis=1)
    f = fhat.ravel()
    w = np.asarray(w, float)
    out = np.empty((kv.shape[0], 4), complex)
    for s in range(0, kv.shape[0], chunk):
        u0 = f[s:s + chunk, None] * w[None, :]
        out[s:s + chunk] = u0 if t == 0 else two_sided_apply(b, F, c, kv[s:s + chunk], t, u0)
    return out.reshape(N, N, 4)


def to_P(uhat, N, L):
    """Inverse continuous FT on the grid; returns (4, N, N) complex."""
    _, k, dP = _axes(N, L)
    ph = np.exp(-1j * L * k)[:, None] * np.exp(-1j * L * k)[None, :]
    return np.stack([ifft2(uhat[:, :, c] * ph) / dP ** 2 for c in range(4)])


def _eigs_gram(A, trans, acc=None):
    C = dsyrk(1.0, A, trans=trans) if acc is None else acc
    lam = eigvalsh(C, lower=False, check_finite=False)
    return np.clip(lam[::-1], 0.0, None)


def spectra(u):
    """Gram eigenvalues (= squared singular values, descending) of each component and of the two unfoldings of the
    common-electronic-basis Tucker-2 format; u (4, N, N) real."""
    N = u.shape[1]
    comp = []
    G1 = np.zeros((N, N), order="F")
    G2 = np.zeros((N, N), order="F")
    for c in range(4):
        A = np.asfortranarray(u[c])
        Cc = dsyrk(1.0, A, trans=0)
        G1 += Cc
        comp.append(np.clip(eigvalsh(Cc, lower=False, check_finite=False)[::-1], 0.0, None))
        G2 = dsyrk(1.0, A, beta=1.0, c=G2, trans=1, overwrite_c=1)
    m1 = np.clip(eigvalsh(G1, lower=False, check_finite=False)[::-1], 0.0, None)
    m2 = np.clip(eigvalsh(G2, lower=False, check_finite=False)[::-1], 0.0, None)
    return comp, m1, m2


def ranks_from(lam, total2, taus=TAUS, factor=1.0):
    """min r with sum_{i >= r} lam_i <= (factor tau)^2 total2 (lam descending)."""
    tail = np.concatenate([np.cumsum(lam[::-1])[::-1], [0.0]])     # tail[r] = sum_{i>=r} lam_i
    out = {}
    for tau in taus:
        thr = (factor * tau) ** 2 * total2
        out[f"{tau:g}"] = int(np.argmax(tail <= thr))
    return out


def dense_dims(u, uhat, N, L, taus=TAUS):
    """Landau-Pollak-Slepian counts n_a = ceil(X_a K_a / pi) per axis (see runbook)."""
    P, k, dP = _axes(N, L)
    e = np.sum(u * u, axis=0)
    E = np.sum(np.abs(uhat) ** 2, axis=2)
    out = {}
    order = np.argsort(np.abs(k), kind="stable")
    kab = np.abs(k)[order]
    for tau in taus:
        nn = []
        for ax in (0, 1):
            m = e.sum(axis=1 - ax)
            cdf = np.cumsum(m) / m.sum()
            lo = int(np.searchsorted(cdf, tau * tau / 8))
            hi = int(np.searchsorted(cdf, 1 - tau * tau / 8))
            X = (min(hi, N - 1) - lo + 1) * dP
            mk = E.sum(axis=1 - ax)[order]
            cm = np.cumsum(mk) / mk.sum()
            j = int(np.searchsorted(cm, 1 - tau * tau / 4))
            K = float(kab[min(j, N - 1)])
            nn.append(max(1, int(math.ceil(X * K / math.pi))))
        out[f"{tau:g}"] = nn
    return out


def _enc(lam, total2, nmax=800, floor=1e-9):
    s = np.sqrt(lam / total2)
    s = s[:nmax]
    s = s[s > floor]
    return [round(float(x), 3) for x in np.log10(s)]


def analyse(u, uhat, N, L, taus=TAUS):
    """All Task 3 metrics for one state; u (4, N, N) real, uhat (N, N, 4)."""
    P, _, dP = _axes(N, L)
    tot2 = float(np.sum(u * u))
    cn2 = [float(np.sum(u[c] * u[c])) for c in range(4)]
    comp, m1, m2 = spectra(u)
    res = {"norm2": tot2, "comp_norm_rel": [math.sqrt(x / tot2) for x in cn2]}
    rc = {}
    for c in range(4):
        rc[c] = ranks_from(comp[c], cn2[c], taus) if cn2[c] > 1e-28 * tot2 else {f"{t:g}": 0 for t in taus}
    res["rank_comp"] = rc
    res["rank_lb"] = {"m1": ranks_from(m1, tot2, taus), "m2": ranks_from(m2, tot2, taus)}
    res["rank_hosvd"] = {"m1": ranks_from(m1, tot2, taus, 1 / math.sqrt(2)),
                         "m2": ranks_from(m2, tot2, taus, 1 / math.sqrt(2))}
    nd = dense_dims(u, uhat, N, L, taus)
    res["dense_n"] = nd
    cr, fr = {}, {}
    for tau in taus:
        key = f"{tau:g}"
        r1, r2 = res["rank_hosvd"]["m1"][key], res["rank_hosvd"]["m2"][key]
        n1, n2 = nd[key]
        cr[key] = 4 * n1 * n2 / (4 * r1 * r2 + n1 * r1 + n2 * r2)
        fr[key] = max(r1 / n1, r2 / n2)
    res["CR"] = cr
    res["rank_fraction"] = fr
    res["spectra_log10"] = {"m1": _enc(m1, tot2), "m2": _enc(m2, tot2),
                            "comp": [_enc(comp[c], max(cn2[c], 1e-300)) for c in range(4)]}
    tr = float(u[0].sum() * dP * dP)
    res["trace"] = tr
    res["neg_mass_over_trace"] = float(-np.minimum(u[0], 0).sum() * dP * dP / tr)
    res["L1_over_trace"] = float(np.abs(u[0]).sum() * dP * dP / tr)
    return res


def adapted_polar(b, F, c, fam, t, kap=KAP, lam=LAM, n_phi=256, taus=TAUS):
    """Ranks of u^(k, t) on the characteristic-adapted scaled-polar grid k = (rho cos phi / kap, rho sin phi / lam):
    weighted matrices sqrt(w_i rho_i) u^_c(rho_i, phi_j); component, mode-rho and mode-phi (common basis) ranks."""
    s = fam["sigma"]
    kenv = math.sqrt(2 * math.log(1e10)) / s
    rmax = max(kap, lam) * kenv
    nr = int(2 * math.ceil(abs(t) * rmax) + 128)
    x, wq = np.polynomial.legendre.leggauss(nr)
    rho = 0.5 * rmax * (x + 1)
    wr = 0.5 * rmax * wq
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    R, PH = np.meshgrid(rho, phi, indexing="ij")
    k1, k2 = R * np.cos(PH) / kap, R * np.sin(PH) / lam
    kv = np.stack([k1.ravel(), k2.ravel()], axis=1)
    c1, c2 = fam["centre"]
    fh = 2 * np.pi * s * s * np.exp(-0.5 * s * s * (kv[:, 0] ** 2 + kv[:, 1] ** 2) - 1j * (kv[:, 0] * c1 + kv[:, 1] * c2))
    u0 = fh[:, None] * np.asarray(fam["w"], float)[None, :]
    uh = two_sided_apply(b, F, c, kv, t, u0).reshape(nr, n_phi, 4)
    A = np.sqrt(wr * rho)[:, None, None] * uh
    tot2 = float(np.sum(np.abs(A) ** 2))
    out = {"n_rho": nr, "n_phi": n_phi, "rho_max": rmax}
    comp = {}
    for cc in range(4):
        Ac = A[:, :, cc]
        n2 = float(np.sum(np.abs(Ac) ** 2))
        comp[cc] = ranks_from(np.linalg.svd(Ac, compute_uv=False) ** 2, n2, taus) if n2 > 1e-28 * tot2 else \
            {f"{t_:g}": 0 for t_ in taus}
    out["rank_comp"] = comp
    m1 = np.linalg.svd(A.reshape(nr, -1), compute_uv=False) ** 2
    m2 = np.linalg.svd(np.transpose(A, (1, 0, 2)).reshape(n_phi, -1), compute_uv=False) ** 2
    out["rank_lb"] = {"rho": ranks_from(m1, tot2, taus), "phi": ranks_from(m2, tot2, taus)}
    out["rank_hosvd"] = {"rho": ranks_from(m1, tot2, taus, 1 / math.sqrt(2)),
                         "phi": ranks_from(m2, tot2, taus, 1 / math.sqrt(2))}
    return out
