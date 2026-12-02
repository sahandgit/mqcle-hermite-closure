#!/usr/bin/env python3
"""G09-P P1h: Eq. (27) from the z-space flow and Eq. (28) (both the instruction's Q*, tau* form and the G09-O Q, tau form)
against the z-space operator Eq. (12) on random nonlinear polynomials and on a zero-pullback function; generic real
h0(R), bx(R), bz(R), V(R).  Usage: g09p_p1h.py RUN_DIR"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np, sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g09p_sym import SIG, s0, Sx, Sy, Sz, R, P, SV
z = sp.symbols("z1:5", real=True); zz = sp.Matrix(z); M = sp.Symbol("M", positive=True)
h0, bx, bz, V = (sp.Function(n, real=True)(R) for n in ("h0", "bx", "bz", "V"))
h = h0 * SIG[0] + bx * SIG[1] + bz * SIG[3]
def realform(X):
    Re, Im = X.applyfunc(lambda u: sp.re(sp.expand(u))), X.applyfunc(lambda u: sp.im(sp.expand(u)))
    return sp.Matrix(sp.BlockMatrix([[Re, -Im], [Im, Re]]))
HH = realform(h); HHp = HH.diff(R); J = sp.Matrix(sp.BlockMatrix([[sp.zeros(2), sp.eye(2)], [-sp.eye(2), sp.zeros(2)]]))
Sr = [realform(S) for S in SIG]; sz = [sp.expand((zz.T * Sr[a] * zz)[0, 0] / 4) for a in range(4)]
pull = dict(zip(SV, sz))
fz = J * HH * zz; fP = -sp.diff(V, R) - sp.Rational(1, 4) * ((zz.T * HHp * zz)[0, 0] - HHp.trace())
b = sp.Matrix([bx, 0, bz]); S = sp.Matrix([Sx, Sy, Sz]); mu0, mu = sp.diff(h0, R), b.diff(R)
fred = [0, *(2 * b.cross(S)), P / M, -sp.diff(V, R) - mu0 * (s0 - 1) - mu.dot(S)]
hp = h.diff(R)
Q = [[sp.expand(sum(((SIG[a] * hp * SIG[c] + SIG[c] * hp * SIG[a]) * SIG[e]).trace() * SV[e] for e in range(4))) for c in range(4)] for a in range(4)]
tau = [sp.expand(2 * (hp * SIG[a]).trace()) for a in range(4)]
Qs = [[sp.expand((zz.T * Sr[a] * HHp * Sr[c] * zz)[0, 0] / 4) for c in range(4)] for a in range(4)]   # instruction's Q*(z)
taus = [sp.expand((HHp * Sr[a]).trace() / 2) for a in range(4)]                                        # instruction's tau*
def Cz(F): return sp.expand(sum(HHp[i, k] * sp.diff(F, z[i], z[k], P) for i in range(4) for k in range(4) if HHp[i, k] != 0) / 4)
def Cred(U): return sp.expand(sp.diff(sp.Rational(1, 4) * sum(Q[a][c] * sp.diff(U, SV[a], SV[c]) for a in range(4) for c in range(4))
                                      + sp.Rational(1, 2) * sum(tau[a] * sp.diff(U, SV[a]) for a in range(4)), P) / 4)
def Cstar(U):   # Eq. (28) with Q*, tau* evaluated in z (derivatives of U in reduced coordinates, then pulled back)
    inner = sum(Qs[a][c] * sp.diff(U, SV[a], SV[c]).subs(pull) for a in range(4) for c in range(4)) + sum(taus[a] * sp.diff(U, SV[a]).subs(pull) for a in range(4))
    return sp.expand(sp.diff(inner, P) / 4)
def Az(F): return sp.expand(sum(fz[i] * sp.diff(F, z[i]) for i in range(4)) + P / M * sp.diff(F, R) + fP * sp.diff(F, P))
def Ared(U): return sp.expand(sum(fi * sp.diff(U, x) for fi, x in zip(fred, SV + [R, P]) if fi != 0))
def main():
    t0, out = time.time(), {}
    out["eq27_s"] = all(sp.expand(sum(sp.diff(sz[a], z[i]) * fz[i] for i in range(4)) - sp.sympify(fred[a]).subs(pull)) == 0 for a in range(4))
    out["eq27_P"] = sp.expand(fP - fred[5].subs(pull)) == 0
    rng = np.random.default_rng(20261116); rr = lambda: sp.Rational(int(rng.integers(-9, 10)), int(rng.integers(1, 8)))
    mons = [m for m in itertools.product(range(5), repeat=6) if sum(m[:4]) <= 4 and m[4] <= 2 and m[5] <= 2 and sum(m) <= 6]
    res = []
    for k in range(5):
        U = sum(rr() * sp.prod([v**e for v, e in zip(SV + [R, P], m)]) for m in [mons[i] for i in rng.choice(len(mons), 14, replace=False)])
        U += rr() * Sx * Sz * P + rr() * s0**2 * Sy * P**2 * R          # ensure P-dependent nonlinear terms
        F = sp.expand(U.subs(pull)); cz = Cz(F)
        res.append({"C_red_eq_z": sp.expand(Cred(U).subs(pull) - cz) == 0, "C_star_eq_z": sp.expand(Cstar(U) - cz) == 0,
                    "A_red_eq_z": sp.expand(Ared(U).subs(pull) - Az(F)) == 0, "Cz_nonzero": cz != 0})
    out["random_polynomials"] = res
    g = sp.Function("g", real=True)(R, P); U0 = (s0**2 - Sx**2 - Sy**2 - Sz**2) * g
    out["zero_pullback_U0"] = sp.expand(U0.subs(pull)) == 0
    out["zero_pullback_Cred"] = sp.expand(Cred(U0).subs(pull)) == 0
    out["zero_pullback_Cstar"] = sp.expand(Cstar(U0)) == 0
    out["zero_pullback_Cred_offmanifold_nonzero"] = Cred(U0) != 0
    out["seconds"] = round(time.time() - t0, 1)
    out["PASS"] = out["eq27_s"] and out["eq27_P"] and all(all(r.values()) for r in res) and out["zero_pullback_U0"] and out["zero_pullback_Cred"] and out["zero_pullback_Cstar"]
    Path(sys.argv[1], "g09p_p1h.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
if __name__ == "__main__": main()
