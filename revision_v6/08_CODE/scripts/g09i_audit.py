#!/usr/bin/env python3
"""G09-I novelty audit: structural identities of the frozen-R force (+ rotation) generator.

S1  Acoustic equivalence.  For rank-two F, M = Gamma^{1/2}, Q = F M^{-1} (orthonormal columns), n = unit normal of
    range(F), T = diag(1, [Q^T; n^T]) (orthogonal):
        U_F(k, t) = e^{i t a.k} T^T [U_ac(M k, t) (+) 1] T,
    U_ac(kappa, t) = exp(i t [[0, kappa^T], [kappa, 0]]) is unit-speed isotropic 2D linear acoustics. In momentum
    coordinates y = M^{-1} P (k -> M k) and the frame translating with the scalar force, the physical force sector is the
    'wave equation system' (u0, w = Q^T u) plus one stationary component n.u.
S2  Dispersion with electronic rotation.  For H = A(w) - i Om, Om = [[0, 0], [0, 2[b]x]] (generator i H),
        det(lam - H) = lam^4 - lam^2 (|w|^2 + 4|b|^2) + 4 (b.w)^2 ,      w = F k.
S3  Real two-state Hamiltonians (no sigma_y): b(R) and every f_j lie in the x-z plane, so b.n = 0 for all R. The
    rotation-compatible single-kernel case b || n (Klein-Gordon, omega^2 = k^T Gamma k + 4|b|^2) cannot occur.
S4  Klein-Gordon kernel for b || n: sin(t omega)/omega with omega^2 = |kappa|^2 + m^2 has the Poisson-type kernel
        S_t^m f(y) = (t / 2 pi) int_0^{2pi} int_0^{pi/2} sin(psi) cos(m t cos(psi)) f(y + t sin(psi) e_theta) dpsi dtheta,
    checked against the Fourier multiplier for a Gaussian.
S5  Commutators: [Om, A(f_j)] for the LVC configurations used in G09-I (in-plane b) is nonzero.
Usage: g09i_audit.py OUTDIR
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09i_wave import A_of, symbol_U  # noqa: E402


def cross_mat(b):
    b = np.asarray(b, float)
    return np.array([[0.0, -b[2], b[1]], [b[2], 0.0, -b[0]], [-b[1], b[0], 0.0]])


def sqrtm_spd(G):
    w, V = np.linalg.eigh(G)
    return (V * np.sqrt(w)) @ V.T


def s1_acoustic(rng, ntrial=200):
    worst = 0.0
    for _ in range(ntrial):
        F = rng.normal(size=(3, 2))
        a = rng.normal(size=2)
        k = rng.normal(size=2) * rng.uniform(0.1, 5.0)
        t = rng.uniform(-4.0, 4.0)
        M = sqrtm_spd(F.T @ F)
        Q = F @ np.linalg.inv(M)
        n = np.cross(F[:, 0], F[:, 1])
        n /= np.linalg.norm(n)
        T = np.zeros((4, 4))
        T[0, 0] = 1.0
        T[1:3, 1:] = Q.T
        T[3, 1:] = n
        kap = M @ k
        Aac = np.zeros((3, 3))
        Aac[0, 1:] = kap
        Aac[1:, 0] = kap
        Uac = np.eye(4, dtype=complex)
        Uac[:3, :3] = expm(1j * t * Aac)
        lhs = symbol_U(k, t, F, a)[0]
        rhs = np.exp(1j * t * (a @ k)) * (T.T @ Uac @ T)
        worst = max(worst, np.abs(lhs - rhs).max(), np.abs(T @ T.T - np.eye(4)).max())
    return {"trials": ntrial, "max_abs_dev": worst, "PASS": bool(worst < 1e-12)}


def s2_dispersion(rng, ntrial=500):
    worst = 0.0
    for _ in range(ntrial):
        w = rng.normal(size=3) * rng.uniform(0.1, 4.0)
        b = rng.normal(size=3) * rng.uniform(0.0, 2.0)
        Om = np.zeros((4, 4))
        Om[1:, 1:] = 2.0 * cross_mat(b)
        H = A_of(w) - 1j * Om
        c = np.poly(H)
        ref = np.array([1.0, 0.0, -(w @ w + 4 * b @ b), 0.0, 4 * (b @ w) ** 2])
        scale = 1.0 + np.abs(ref).max()
        worst = max(worst, np.abs(c - ref).max() / scale, np.abs(H - H.conj().T).max())
    return {"trials": ntrial, "max_rel_coeff_dev": worst, "PASS": bool(worst < 1e-12)}


def s3_real_hamiltonians(rng, ntrial=200):
    worst = 0.0
    for _ in range(ntrial):
        # h(R) = V_b I + b_x(R) sigma_x + b_z(R) sigma_z with b linear in R (real symmetric 2 x 2); sigma_y component 0
        Bx, Bz = rng.normal(size=2), rng.normal(size=2)
        F = np.array([[Bx[0], Bx[1]], [0.0, 0.0], [Bz[0], Bz[1]]])
        R = rng.normal(size=2)
        b = np.array([Bx @ R, 0.0, Bz @ R])
        n = np.cross(F[:, 0], F[:, 1])
        worst = max(worst, abs(b @ n) / (np.linalg.norm(b) * np.linalg.norm(n) + 1e-300))
    lvc = []
    for kap, lam in [(1.0, 1.0), (1.0, 0.5), (1.0, 0.1)]:
        F = np.array([[0.0, lam], [0.0, 0.0], [kap, 0.0]])
        n = np.cross(F[:, 0], F[:, 1])
        lvc.append({"kappa": kap, "lambda": lam, "normal": (n / np.linalg.norm(n)).tolist()})
    return {"trials": ntrial, "max_abs_cos_b_n": worst, "lvc_normals": lvc, "PASS": bool(worst < 1e-14)}


def s4_klein_gordon(rng):
    sig, m, t = 0.45, 1.3, 1.7
    pts = rng.uniform(-1.5, 1.5, size=(6, 2))
    # Fourier reference on a periodic box (Gaussian decays to < 1e-30 at the boundary)
    L, N = 12.0, 256
    x = (np.arange(N) - N // 2) * (L / N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = np.exp(-(X ** 2 + Y ** 2) / (2 * sig ** 2))
    kk = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    om = np.sqrt(KX ** 2 + KY ** 2 + m ** 2)
    g = np.real(np.fft.ifft2(np.fft.fft2(f) * np.sin(t * om) / om))
    # exact Gaussian Fourier transform evaluated at arbitrary points: direct sum over the grid modes
    fh = np.fft.fft2(f) * np.sin(t * om) / om / N ** 2
    ref = []
    for P in pts:
        ph = np.exp(1j * (KX * (P[0] - x[0]) + KY * (P[1] - x[0])))
        ref.append(np.real(np.sum(fh * ph)))
    ref = np.array(ref)
    # kernel quadrature: Gauss-Legendre in psi with the smoothstep substitution, trapezoid in theta
    nv, nt = 160, 256
    v, wv = np.polynomial.legendre.leggauss(nv)
    v = 0.5 * (v + 1.0)
    wv = 0.5 * wv
    s = v ** 3 * (10 - 15 * v + 6 * v * v)
    ds = 30 * v ** 2 * (1 - v) ** 2
    psi = 0.5 * np.pi * s
    wpsi = 0.5 * np.pi * ds * wv
    th = 2 * np.pi * np.arange(nt) / nt
    out = []
    for P in pts:
        r = t * np.sin(psi)[:, None]
        Xq = P[0] + r * np.cos(th)[None, :]
        Yq = P[1] + r * np.sin(th)[None, :]
        fq = np.exp(-(Xq ** 2 + Yq ** 2) / (2 * sig ** 2))
        wgt = (np.sin(psi) * np.cos(m * t * np.cos(psi)) * wpsi)[:, None] * (2 * np.pi / nt)
        out.append(t / (2 * np.pi) * np.sum(wgt * fq))
    out = np.array(out)
    err = np.abs(out - ref).max() / np.abs(ref).max()
    grid_check = np.abs(g).max()
    return {"m": m, "t": t, "sigma": sig, "points": len(pts), "max_rel_err": err, "ref_max": float(np.abs(ref).max()),
            "grid_max": float(grid_check), "PASS": bool(err < 1e-10)}


def s5_commutators():
    rows = []
    for kap, lam in [(1.0, 1.0), (1.0, 0.5), (1.0, 0.1)]:
        F = np.array([[0.0, lam], [0.0, 0.0], [kap, 0.0]])
        b = np.array([lam * 0.3, 0.0, kap * 0.4])  # b(R) at R = (0.4, 0.3): in the x-z plane
        Om = np.zeros((4, 4))
        Om[1:, 1:] = 2 * cross_mat(b)
        c = max(np.abs(Om @ A_of(F[:, j]) - A_of(F[:, j]) @ Om).max() for j in range(2))
        rows.append({"kappa": kap, "lambda": lam, "max_commutator": c})
    return {"rows": rows, "PASS": bool(min(r["max_commutator"] for r in rows) > 1e-3)}


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261114)
    t0 = time.perf_counter()
    res = {"S1_acoustic_equivalence": s1_acoustic(rng), "S2_rotation_dispersion": s2_dispersion(rng),
           "S3_real_hamiltonians": s3_real_hamiltonians(rng), "S4_klein_gordon_kernel": s4_klein_gordon(rng),
           "S5_commutators": s5_commutators()}
    res["ALL_PASS"] = all(v["PASS"] for v in res.values() if isinstance(v, dict))
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out / "g09i_audit.json").write_text(json.dumps(res, indent=1, default=float))
    print("audit", {k: v["PASS"] for k, v in res.items() if isinstance(v, dict)}, "ALL_PASS", res["ALL_PASS"])
    return 0 if res["ALL_PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
