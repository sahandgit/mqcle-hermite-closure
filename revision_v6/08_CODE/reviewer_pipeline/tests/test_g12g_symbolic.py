"""G12-G symbolic self-test (registration 02_ALGORITHMS/G12G_REGISTRATION.md, section B): harmonic selection on the PF ring.
For the exact MQCLE generator L = A + C (c = 1/8, generic V0(R), h(R), M) and the projected observables p2, Re rho12, Im rho12,
the Taylor coefficients u_k = L^k phi_O / c_ring on the ring n1 = 3/2, n2 = 1/4 have relative-phase harmonics
  m = 0: (Y_k)_11,  m = +1: kappa (Y_k)_12,  m = -1: kappa (Y_k)_21,  |m| >= 2: 0,   kappa = sqrt(n1)/2 / (n1 - 1/4),
with Y_k the k-th Heisenberg derivative of the operator; A2 adds an R-dependent observable (I + u1(R) sx + u3(R) sz)/2 with
generic u1, u3 (the adiabatic projector class).  Power check: for PF-PBME (c = 0) the m = 2 coefficient of p2 is zero
for k <= 2 and non-zero at k = 3 (closure violation of order t^3).  sympy only."""
import sympy as sp
from reviewer_pipeline.tests.test_g12e_symbolic import _setup


def test_symbolic_harmonic_selection(K=4):
    r1, r2, p1, p2, R, P, M, c, V0, h11, h12, h22 = _setup(); X, Pm = (r1, r2), (p1, p2); half = sp.Rational(1, 2)
    h = [[h11, h12], [h12, h22]]; hp = [[sp.diff(h[a][b], R) for b in range(2)] for a in range(2)]
    H = P**2 / (2 * M) + V0 + half * sum(h[a][b] * (X[a] * X[b] + Pm[a] * Pm[b]) for a in range(2) for b in range(2)) - (h11 + h22) / 2
    dHdR, dHx, dHp = sp.diff(H, R), [sp.diff(H, x) for x in X], [sp.diff(H, q) for q in Pm]
    def d2g(f, x, y):            # G^-1 d_x d_y (f G), G = exp(-2 s0)
        return sp.diff(sp.diff(f, x), y) - 2 * x * sp.diff(f, y) - 2 * y * sp.diff(f, x) + 4 * x * y * f - (2 * f if x == y else 0)
    def L(f):                    # G^-1 L (f G); A preserves s0
        out = sp.diff(f, R) * P / M - sp.diff(f, P) * dHdR + sum(sp.diff(f, X[a]) * dHp[a] - sp.diff(f, Pm[a]) * dHx[a] for a in range(2)); fP = sp.diff(f, P)
        if fP != 0: out += c * sum(hp[a][b] * (d2g(fP, X[a], X[b]) + d2g(fP, Pm[a], Pm[b])) for a in range(2) for b in range(2))
        return sp.expand(out)
    hm = sp.Matrix(h); F = sp.diff(V0, R) * sp.eye(2) + hm.diff(R)
    def Lop(Y):
        YP = Y.diff(P); return (sp.I * (hm * Y - Y * hm) + (P / M) * Y.diff(R) - (F * YP + YP * F) / 2).applyfunc(sp.expand)
    S1, S2 = r1 * r2 + p1 * p2, r1 * p2 - r2 * p1
    u1, u3 = sp.Function("u1")(R), sp.Function("u3")(R); s0x, S3x = (r1**2 + p1**2 + r2**2 + p2**2) / 2, (r1**2 + p1**2 - r2**2 - p2**2) / 2
    obs = {"p2": (4 * (2 * (r2**2 + p2**2) - 1), sp.Matrix([[0, 0], [0, 1]])), "re_c12": (8 * S1, sp.Matrix([[0, half], [half, 0]])),
           "im_c12": (-8 * S2, sp.Matrix([[0, sp.I / 2], [-sp.I / 2, 0]])),
           "p_up_generic_R": (8 * ((s0x - half) + u1 * S1 + u3 * S3x), (sp.eye(2) + u1 * sp.Matrix([[0, 1], [1, 0]]) + u3 * sp.Matrix([[1, 0], [0, -1]])) / 2)}
    n1 = sp.Rational(3, 2); w = sp.symbols("w"); kap = sp.sqrt(n1) / 2 / (n1 - sp.Rational(1, 4)); nrm = 16 * (n1 - sp.Rational(1, 4))
    ring = {r1: sp.sqrt(2 * n1), p1: 0, r2: (w + 1 / w) / (2 * sp.sqrt(2)), p2: (w - 1 / w) / (2 * sp.I * sp.sqrt(2))}
    exact, pbme_m2 = {}, {}
    for name, (fp, Xop) in obs.items():
        Y, f = Xop, fp
        for k in range((min(K, 3) if name == "p_up_generic_R" else K) + 1):          # R-dependent class to order 3 (cost)
            for cv, tag in ((sp.Rational(1, 8), "exact"), (0, "pbme")):
                D = 2 * K + 6; u = sp.expand(f.subs(c, cv).subs(ring) * w**D / nrm); coef = {}
                for mon, v in sp.collect(u, w, evaluate=False).items():
                    m = int(sp.degree(mon, w)) - D; coef[m] = sp.expand(coef.get(m, 0) + v)
                if tag == "exact":
                    ok = all(sp.simplify(v) == 0 for m, v in coef.items() if abs(m) >= 2)
                    ok &= sp.simplify(coef.get(0, 0) - Y[0, 0]) == 0 and sp.simplify(coef.get(1, 0) - kap * Y[0, 1]) == 0 and sp.simplify(coef.get(-1, 0) - kap * Y[1, 0]) == 0
                    exact[f"{name}|k={k}"] = bool(ok)
                elif name == "p2":
                    pbme_m2[k] = sp.simplify(coef.get(2, 0)) != 0
            if k < (min(K, 3) if name == "p_up_generic_R" else K): Y, f = Lop(Y), L(f)
    assert all(exact.values()), {k: v for k, v in exact.items() if not v}
    assert [pbme_m2[k] for k in range(3)] == [False, False, False] and pbme_m2[3], pbme_m2
    return {"K": K, "exact_selection_and_coefficients": exact, "pbme_p2_m2_nonzero_by_k": {str(k): bool(v) for k, v in pbme_m2.items()}}
