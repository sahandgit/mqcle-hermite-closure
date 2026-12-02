"""G12-E symbolic self-tests (derivation 02_ALGORITHMS/G12E_PF_DERIVATION.md section 5.1): exact short-time Taylor test of the
exact MQCLE for p2, Re rho12, Im rho12 (generic V0(R), h(R), M; c fixed by matching the exact density), and the PF kernel
identity C(fG)/G = Cf + q dPf - V(dPf)/2.  sympy only; ~0.5 min."""
import itertools
import sympy as sp


def _setup():
    r1, r2, p1, p2, R, P = sp.symbols('r1 r2 p1 p2 R P', real=True); M = sp.symbols('M', positive=True); c = sp.symbols('c')
    V0, h11, h12, h22 = [sp.Function(n)(R) for n in ('V0', 'h11', 'h12', 'h22')]
    return r1, r2, p1, p2, R, P, M, c, V0, h11, h12, h22


def test_symbolic_exactness_and_nonequivalence(K=4):
    r1, r2, p1, p2, R, P, M, c, V0, h11, h12, h22 = _setup(); X, Pm = (r1, r2), (p1, p2); half = sp.Rational(1, 2)
    h = [[h11, h12], [h12, h22]]; hp = [[sp.diff(h[a][b], R) for b in range(2)] for a in range(2)]
    H = P**2 / (2 * M) + V0 + half * sum(h[a][b] * (X[a] * X[b] + Pm[a] * Pm[b]) for a in range(2) for b in range(2)) - (h11 + h22) / 2
    dHdR, dHx, dHp = sp.diff(H, R), [sp.diff(H, x) for x in X], [sp.diff(H, q) for q in Pm]
    def d2(f, x, y, gauss):
        e = sp.diff(sp.diff(f, x), y)
        return e if not gauss else e - 2 * x * sp.diff(f, y) - 2 * y * sp.diff(f, x) + 4 * x * y * f - (2 * f if x == y else 0)
    def L(f, gauss):
        out = sp.diff(f, R) * P / M - sp.diff(f, P) * dHdR + sum(sp.diff(f, X[a]) * dHp[a] - sp.diff(f, Pm[a]) * dHx[a] for a in range(2)); fP = sp.diff(f, P)
        if fP != 0: out += c * sum(hp[a][b] * (d2(fP, X[a], X[b], gauss) + d2(fP, Pm[a], Pm[b], gauss)) for a in range(2) for b in range(2))
        return sp.expand(out)
    hm = sp.Matrix(h); F = sp.diff(V0, R) * sp.eye(2) + hm.diff(R)
    def Lop(Y):
        YP = Y.diff(P); return (sp.I * (hm * Y - Y * hm) + (P / M) * Y.diff(R) - (F * YP + YP * F) / 2).applyfunc(sp.expand)
    df2 = lambda n: sp.factorial2(n) if n > 0 else 1
    gm = lambda e, v: 0 if e % 2 else v ** (e // 2) * df2(e - 1)
    rm = lambda i, j, n: 0 if (i % 2 or j % 2) else (2 * n) ** ((i + j) // 2) * df2(i - 1) * df2(j - 1) / df2(i + j)
    Eg = lambda f, v: sp.expand(sum(co * gm(a, v) * gm(b, v) * gm(cc, v) * gm(d, v) for (a, b, cc, d), co in sp.Poly(f, r1, p1, r2, p2).terms()))
    Er = lambda f, n1, n2: sp.expand(sum(co * rm(a, b, n1) * rm(cc, d, n2) for (a, b, cc, d), co in sp.Poly(f, r1, p1, r2, p2).terms()))
    w1 = 2 * (r1**2 + p1**2) - 1; S1, S2 = r1 * r2 + p1 * p2, r1 * p2 - r2 * p1
    obs = {"p2": ((r2**2 + p2**2) / 2 - half, 4 * (2 * (r2**2 + p2**2) - 1), sp.Matrix([[0, 0], [0, 1]])),
           "re_c12": (S1 / 2, 8 * S1, sp.Matrix([[0, half], [half, 0]])), "im_c12": (-S2 / 2, -8 * S2, sp.Matrix([[0, sp.I / 2], [-sp.I / 2, 0]]))}
    Pi1 = 4 * (2 * (r1**2 + p1**2) + 2 * (r2**2 + p2**2) - 2)
    reps = {"EX": (False, lambda f: Eg(f * w1, half)), "FOC": (False, lambda f: Er(f, sp.Rational(3, 2), half))}
    for n in (sp.Rational(5, 4), sp.Rational(3, 2), sp.Integer(2)):
        reps[f"PF{n}"] = (True, (lambda nn: (lambda f: Er(f, nn, sp.Rational(1, 4)) / Er(Pi1, nn, sp.Rational(1, 4))))(n))
    out, cval = {}, None
    for name_o, (fu, fp, Xop) in obs.items():
        Y = Xop; mop = []
        for k in range(K + 1): mop.append(sp.expand(Y[0, 0])); Y = Lop(Y)
        ch = {False: [fu], True: [fp]}
        for g in (False, True):
            for k in range(K): ch[g].append(L(ch[g][-1], g))
        if cval is None:
            for k in range(K + 1):
                dd = sp.expand(reps["EX"][1](ch[False][k]) - mop[k])
                if dd != 0:
                    cval = sp.simplify(-dd.subs(c, 0) / sp.diff(dd, c)); break
        for rep, (g, Ef) in reps.items():
            out[(rep, name_o)] = [sp.expand((Ef(ch[g][k]) - mop[k]).subs(c, cval)) == 0 for k in range(K + 1)]
    assert cval == sp.Rational(1, 8), cval
    for (rep, o), z in out.items():
        if rep != "FOC": assert all(z), (rep, o, z)
    assert not all(out[("FOC", "p2")]), "focused-ring power check: expected a non-zero Taylor deviation"
    return {"c": str(cval), "K": K, "exact": {f"{r}|{o}": z for (r, o), z in out.items()}}


def test_symbolic_pf_kernel_identity():
    r1, r2, p1, p2, R, P, M, c, V0, h11, h12, h22 = _setup(); X, Pm = (r1, r2), (p1, p2)
    hp = [[sp.diff(h11, R), sp.diff(h12, R)], [sp.diff(h12, R), sp.diff(h22, R)]]
    s0 = (r1**2 + p1**2 + r2**2 + p2**2) / 2; S1 = r1 * r2 + p1 * p2; S2 = r1 * p2 - r2 * p1; S3 = (r1**2 + p1**2 - r2**2 - p2**2) / 2; G = sp.exp(-2 * s0)
    Cd = lambda g: sp.Rational(1, 8) * sum(hp[a][b] * (sp.diff(sp.diff(g, P), X[a], X[b]) + sp.diff(sp.diff(g, P), Pm[a], Pm[b])) for a in range(2) for b in range(2))
    ys = sp.symbols('y0:4'); yx = (s0, S1, S2, S3); mons = [m for m in itertools.product(range(3), repeat=4) if sum(m) <= 2]; co = sp.symbols(f'a0:{len(mons)}')
    fy = P * sum(cc * sp.Mul(*[y**e for y, e in zip(ys, m)]) for cc, m in zip(co, mons)); fx = fy.subs(dict(zip(ys, yx)))
    lhs = sp.expand(sp.powsimp(Cd(fx * G) / G) - Cd(fx))
    hb, Dl, c12 = (hp[0][0] + hp[1][1]) / 2, (hp[0][0] - hp[1][1]) / 2, hp[0][1]
    q = sp.Rational(1, 2) * sum(hp[a][b] * (X[a] * X[b] + Pm[a] * Pm[b]) for a in range(2) for b in range(2)) - (hp[0][0] + hp[1][1]) / 2
    Vy = (2 * (hb * ys[0] + Dl * ys[3] + c12 * ys[1]), 2 * (hb * ys[1] + c12 * ys[0]), 2 * hb * ys[2], 2 * (hb * ys[3] + Dl * ys[0]))
    fP = sp.diff(fy, P); rhs = sp.expand(q * fP.subs(dict(zip(ys, yx))) + (-sp.Rational(1, 2) * sum(v * sp.diff(fP, y) for v, y in zip(Vy, ys))).subs(dict(zip(ys, yx))))
    assert sp.expand(lhs - rhs) == 0, "PF kernel identity"
    return {"identity": True, "monomials": len(mons)}
