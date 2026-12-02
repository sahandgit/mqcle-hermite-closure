#!/usr/bin/env python3
"""G09-P gate P1 (a-f): independent exact checks of Eqs. (1)-(17) and (34) of the G09-P instruction.
Densities are written E(z)*q with E = exp(-|z|^2/2); derivatives act on q through D_i q = d_i q - z_i q.
Usage: g09p_p1a.py RUN_DIR"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np, sympy as sp
from scipy.linalg import expm
R, P = sp.symbols("R P", real=True); M = sp.Symbol("M", positive=True)
def zvars(N): return sp.symbols(f"z1:{2*N+1}", real=True)
def realform(X):
    N = X.shape[0]; Re, Im = X.applyfunc(sp.re), X.applyfunc(sp.im)
    return sp.Matrix(sp.BlockMatrix([[Re, -Im], [Im, Re]]))
def cvec(z, N): return sp.Matrix([(z[k] + sp.I * z[N + k]) / 2 for k in range(N)])
def quad(X, z, N):
    c = cvec(z, N); return sp.expand((c.H * X * c)[0, 0])
def p_of(X, z, N): return sp.expand(4 * quad(X, z, N) - X.trace())
def psi_of(X, z, N): return sp.expand(quad(X, z, N) - X.trace() / 2)
def D(q, zi): return sp.diff(q, zi) - zi * q
def gauss_mean(expr, z):
    """E_phi[expr] for a polynomial in z (unit Gaussian moments)."""
    pol = sp.Poly(sp.expand(expr), *z); tot = 0
    for mon, co in pol.terms():
        if any(k % 2 for k in mon): continue
        tot += co * sp.prod([sp.factorial2(k - 1) if k else 1 for k in mon])
    return sp.simplify(tot)
def herm(n, x):
    return sp.expand(sp.hermite_prob(n, x)) if hasattr(sp, "hermite_prob") else sp.expand(2 ** (-sp.Rational(n, 2)) * sp.hermite(n, x / sp.sqrt(2)))
def model(N, generic=True):
    if N == 2:
        h0, bx, bz = (sp.Function(n, real=True)(R) for n in ("h0", "bx", "bz"))
        h = sp.Matrix([[h0 + bz, bx], [bx, h0 - bz]])
    else:
        f = {}
        for i in range(N):
            for j in range(i, N): f[i, j] = f[j, i] = sp.Function(f"h{i}{j}", real=True)(R)
        h = sp.Matrix(N, N, lambda i, j: f[i, j])
    V = sp.Function("V", real=True)(R)
    r = sp.Matrix(N, N, lambda i, j: 0)
    for i in range(N):
        r[i, i] = sp.Function(f"d{i}", real=True)(R, P)
        for j in range(i + 1, N):
            a, b = sp.Function(f"a{i}{j}", real=True)(R, P), sp.Function(f"b{i}{j}", real=True)(R, P)
            r[i, j], r[j, i] = a + sp.I * b, a - sp.I * b
    return h, V, r
def L_on_physical(N, csign=1, with_c=True):
    z = zvars(N); h, V, rho = model(N); HH = realform(h); HHp = HH.diff(R)
    J = sp.Matrix(sp.BlockMatrix([[sp.zeros(N), sp.eye(N)], [-sp.eye(N), sp.zeros(N)]]))
    zz = sp.Matrix(z); fz = J * HH * zz
    fP = -sp.diff(V, R) - sp.Rational(1, 4) * ((zz.T * HHp * zz)[0, 0] - HHp.trace())
    q = p_of(rho, z, N)
    Aq = -(sum(fz[i] * sp.diff(q, z[i]) for i in range(2 * N)) + P / M * sp.diff(q, R) + fP * sp.diff(q, P))
    Cq = 0
    if with_c:
        for i in range(2 * N):
            for k in range(2 * N):
                if HHp[i, k] != 0: Cq += -sp.Rational(1, 4) * HHp[i, k] * D(D(sp.diff(q, P), z[k]), z[i])
    Lq = sp.expand(Aq + csign * Cq)
    Vt = sp.diff(V, R) * sp.eye(N) + h.diff(R); rP = rho.diff(P)
    Lrho = -sp.I * (h * rho - rho * h) - P / M * rho.diff(R) + (Vt * rP + rP * Vt) / 2
    target = p_of(Lrho.applyfunc(sp.expand), z, N)
    return sp.expand(Lq - target)
def main():
    rd, out, t0 = sys.argv[1], {}, time.time()
    # P1a: Hamilton's equations in (r,p) from Eq. (1)/(eq:Hm) give zdot = J H z and the force of Eq. (2)
    N = 2; r_ = sp.symbols("r1:3", real=True); p_ = sp.symbols("p1:3", real=True); h, V, _ = model(2)
    Hm = P**2 / (2 * M) + V + sp.Rational(1, 2) * (sum(h[i, j] * (r_[i] * r_[j] + p_[i] * p_[j]) for i in range(2) for j in range(2)) - h.trace())
    z = zvars(2); sub = {r_[0]: z[0] / sp.sqrt(2), r_[1]: z[1] / sp.sqrt(2), p_[0]: z[2] / sp.sqrt(2), p_[1]: z[3] / sp.sqrt(2)}
    zdot = sp.Matrix([sp.sqrt(2) * sp.diff(Hm, p_[k]) for k in range(2)] + [-sp.sqrt(2) * sp.diff(Hm, r_[k]) for k in range(2)]).subs(sub)
    HH = realform(h); J = sp.Matrix(sp.BlockMatrix([[sp.zeros(2), sp.eye(2)], [-sp.eye(2), sp.zeros(2)]])); zz = sp.Matrix(z)
    eq1 = sp.simplify(sp.expand(Hm.subs(sub) - (P**2 / (2 * M) + V + sp.Rational(1, 4) * ((zz.T * HH * zz)[0, 0] - HH.trace()))))
    eq2z = sp.simplify(sp.expand(zdot - J * HH * zz)); eq2P = sp.simplify(sp.expand(-sp.diff(Hm, R).subs(sub) - (-sp.diff(V, R) - sp.Rational(1, 4) * ((zz.T * HH.diff(R) * zz)[0, 0] - HH.diff(R).trace()))))
    out["P1a"] = {"Hm_eq1_residual_zero": eq1 == 0, "zdot_residual_zero": eq2z == sp.zeros(4, 1), "force_residual_zero": eq2P == 0}
    # P1b: closure reduction, N = 2 and N = 3
    res = {}
    for N in (2, 3):
        d = L_on_physical(N); dA = L_on_physical(N, with_c=False); dm = L_on_physical(N, csign=-1)
        res[f"N{N}"] = {"L_minus_QCLE_zero": d == 0, "A_only_residual_nonzero": dA != 0, "flipped_C_residual_nonzero": dm != 0}
    out["P1b"] = res
    # P1c: Wick identity (8), Eq. (9), Eq. (34)
    wick = {}
    for N in (2, 3):
        z = zvars(N)
        def herm_sym(name):
            X = sp.Matrix(N, N, lambda i, j: 0)
            for i in range(N):
                X[i, i] = sp.Symbol(f"{name}{i}{i}", real=True)
                for j in range(i + 1, N):
                    a, b = sp.symbols(f"{name}r{i}{j} {name}i{i}{j}", real=True); X[i, j], X[j, i] = a + sp.I * b, a - sp.I * b
            return X
        rho, A = herm_sym("r"), herm_sym("A")
        wick[f"N{N}"] = sp.simplify(gauss_mean(p_of(rho, z, N) * psi_of(A, z, N), z) - (rho * A).trace()) == 0
    z = zvars(2); e1 = sp.Matrix([[1, 0], [0, 0]]); p0 = p_of(e1, z, 2)
    n1, n2 = quad(e1, z, 2), quad(sp.Matrix([[0, 0], [0, 1]]), z, 2); psiI = sp.expand(n1 + n2 - 1)
    out["P1c"] = {"wick": wick, "eq9": sp.expand(p0 - (z[0]**2 + z[2]**2 - 1)) == 0,
                  "eq34": [str(gauss_mean(p0, z)), str(gauss_mean(p0 * psiI, z)), str(gauss_mean(p0 * psiI**2, z))]}
    # P1d: adjoints, exact Gaussian-weighted test (N = 2, polynomial model)
    rng = np.random.default_rng(20261116); rr = lambda: sp.Rational(int(rng.integers(-9, 10)), 7)
    hpol = sp.Matrix([[rr() + rr() * R + rr() * R**2, rr() + rr() * R], [0, 0]]); hpol[1, 0] = hpol[0, 1]; hpol[1, 1] = rr() * R + rr() * R**2
    Vpol = rr() * R**2 + rr() * R**4; HH = realform(hpol); HHp = HH.diff(R); zz = sp.Matrix(z)
    fz = J * HH * zz; fP = -sp.diff(Vpol, R) - sp.Rational(1, 4) * ((zz.T * HHp * zz)[0, 0] - HHp.trace())
    vars6 = list(z) + [R, P]
    def rpoly(deg): return sum(rr() * sp.prod([v**k for v, k in zip(vars6, mon)]) for mon in itertools.product(range(3), repeat=6) if sum(mon) <= deg and rng.random() < 0.08)
    g, q = rpoly(3) + z[0] * z[1] * P + z[2]**2 * P * R + z[1] * z[3] * P**2, rpoly(2) + 1
    DR = lambda u: sp.diff(u, R) - 2 * R * u; DP = lambda u: sp.diff(u, P) - 2 * P * u   # weight exp(-R^2-P^2)
    Aq = -(sum(fz[i] * D(q, z[i]) for i in range(4)) + P / M * DR(q) + fP * DP(q))
    Cq = sum(-sp.Rational(1, 4) * HHp[i, k] * D(D(DP(q), z[k]), z[i]) for i in range(4) for k in range(4) if HHp[i, k] != 0)
    Adg = sum(fz[i] * sp.diff(g, z[i]) for i in range(4)) + P / M * sp.diff(g, R) + fP * sp.diff(g, P)
    Cdg = sum(sp.Rational(1, 4) * HHp[i, k] * sp.diff(g, z[i], z[k], P) for i in range(4) for k in range(4) if HHp[i, k] != 0)
    def mean6(expr):
        pol = sp.Poly(sp.expand(expr), *vars6); tot = 0
        for mon, co in pol.terms():
            if any(k % 2 for k in mon): continue
            tot += co * sp.prod([sp.factorial2(k - 1) if k else 1 for k in mon[:4]]) * sp.prod([sp.factorial2(k - 1) / 2**sp.Rational(k, 2) if k else 1 for k in mon[4:]])
        return sp.nsimplify(tot)
    out["P1d"] = {"A_adjoint": sp.simplify(mean6(g * Aq) - mean6(Adg * q)) == 0, "C_adjoint": sp.simplify(mean6(g * Cq) - mean6(Cdg * q)) == 0,
                  "C_pairing_nonzero": mean6(g * Cq) != 0}
    # P1e: Dyson identities (10)-(11) for random matrices
    rs = np.random.default_rng(7); A_ = rs.normal(size=(8, 8)) / 3; C_ = rs.normal(size=(8, 8)) / 3; L_ = A_ + C_; t = 0.7
    xg, wg = np.polynomial.legendre.leggauss(40); s = t * (xg + 1) / 2; ws = t * wg / 2
    D1 = sum(w * expm((t - si) * A_) @ C_ @ expm(si * A_) for si, w in zip(s, ws))
    R2 = sum(w * sum(wu * expm((t - si) * A_) @ C_ @ expm((si - ui) * A_) @ C_ @ expm(ui * L_) for ui, wu in zip(si * (xg + 1) / 2, si * wg / 2)) for si, w in zip(s, ws))
    out["P1e"] = {"residual": float(np.abs(expm(t * L_) - expm(t * A_) - D1 - R2).max())}
    # P1f: Hermite raising, grade content of C rho0 and C^2 rho0
    z = zvars(2); m0_, mx_, mz_ = sp.symbols("m0 mx mz", real=True); hp = sp.Matrix([[m0_ + mz_, mx_], [mx_, m0_ - mz_]])
    HHp = realform(hp); Hn = lambda n: sp.prod([herm(k, zi) for k, zi in zip(n, z)])
    ok_raise = all(sp.expand(D(Hn(n), z[i]) + Hn(tuple(n[j] + (j == i) for j in range(4)))) == 0
                   for n in itertools.product(range(4), repeat=4) if sum(n) <= 3 for i in range(4))
    W = sp.Function("W")(R, P); rho = sp.Matrix([[sp.Symbol("x11", real=True), sp.Symbol("u") + sp.I * sp.Symbol("v")], [sp.Symbol("u") - sp.I * sp.Symbol("v"), sp.Symbol("x22", real=True)]])
    q0 = p_of(rho, z, 2) * W
    Cop = lambda q: sp.expand(sum(-sp.Rational(1, 4) * HHp[i, k] * D(D(sp.diff(q, P), z[k]), z[i]) for i in range(4) for k in range(4) if HHp[i, k] != 0))
    q1 = Cop(q0); q2 = Cop(q1)
    mons = lambda deg: [sp.prod([zi**k for zi, k in zip(z, m)]) for m in itertools.product(range(deg + 1), repeat=4) if sum(m) == deg]
    m1_0 = gauss_mean(q1, z) == 0
    m2_le2 = all(gauss_mean(mm * q2, z) == 0 for d in (0, 1, 2) for mm in mons(d))
    m2_4 = any(gauss_mean(mm * q2, z) != 0 for mm in mons(4))
    ortho = all((gauss_mean(Hn(a) * Hn(b), z) == 0) == (a != b) for a in itertools.product(range(3), repeat=4) for b in itertools.product(range(3), repeat=4) if sum(a) <= 2 and sum(b) <= 4 and a <= b)
    out["P1f"] = {"raising_all_n_le3": ok_raise, "C_rho0_grade0_moment_zero": m1_0, "C2_rho0_moments_deg_le2_zero": m2_le2,
                  "C2_rho0_some_deg4_moment_nonzero": m2_4, "hermite_orthogonality": ortho}
    out["seconds"] = round(time.time() - t0, 1)
    flat = [out["P1a"][k] for k in out["P1a"]] + [v for d in out["P1b"].values() for v in d.values()] + list(wick.values()) + [out["P1c"]["eq9"],
            out["P1c"]["eq34"] == ["1", "1", "3/2"], out["P1d"]["A_adjoint"], out["P1d"]["C_adjoint"], out["P1d"]["C_pairing_nonzero"],
            out["P1e"]["residual"] <= 1e-12] + list(out["P1f"].values())
    out["PASS"] = all(bool(x) for x in flat)
    Path(rd, "g09p_p1a.json").write_text(json.dumps(out, indent=1, default=str) + "\n"); print(json.dumps(out, default=str))
if __name__ == "__main__": main()
