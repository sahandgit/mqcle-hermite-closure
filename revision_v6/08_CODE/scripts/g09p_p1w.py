#!/usr/bin/env python3
"""G09-P P1g (recheck of the notes' Proposition 3): new chain enumeration with generic real h0(R), bx(R), bz(R), V(R)
(two levels, one coordinate).  A chain applies adjoint letters to O in order; a vanishing chain function implies a
vanishing word.  Usage: g09p_p1w.py RUN_DIR GROUP (pbme_int | pbme_pos | cct_pos | cct_int_zero | cct_int_witness)"""
import json, sys, time
from pathlib import Path
import sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g09p_sym import SIG, s0, Sx, Sy, Sz, R, P, SV
M = sp.Symbol("M", positive=True)
h0, bx, bz, V = (sp.Function(n, real=True)(R) for n in ("h0", "bx", "bz", "V"))
b = sp.Matrix([bx, 0, bz]); S = sp.Matrix([Sx, Sy, Sz]); mu0, mu = sp.diff(h0, R), b.diff(R)
F = [0, *(2 * b.cross(S)), P / M, -sp.diff(V, R) - mu0 * (s0 - 1) - mu.dot(S)]
hp = mu0 * SIG[0] + mu[0] * SIG[1] + mu[2] * SIG[3]
Q = [[sp.expand(sum(((SIG[a] * hp * SIG[c] + SIG[c] * hp * SIG[a]) * SIG[e]).trace() * SV[e] for e in range(4))) for c in range(4)] for a in range(4)]
tau = [sp.expand(2 * (hp * SIG[a]).trace()) for a in range(4)]
X = SV + [R, P]
def Ad(U): return sp.expand(sum(fi * sp.diff(U, x) for fi, x in zip(F, X) if fi != 0))
def Cd(U):
    inner = sp.Rational(1, 4) * sum(Q[a][c] * sp.diff(U, SV[a], SV[c]) for a in range(4) for c in range(4) if Q[a][c] != 0) \
        + sp.Rational(1, 2) * sum(tau[a] * sp.diff(U, SV[a]) for a in range(4) if tau[a] != 0)
    return sp.expand(sp.diff(inner, P) / 4)
B = sp.Function("B", real=True)(R)
INT = {"Sz": Sz, "Sx": Sx, "Sy": Sy}; POS = {"SzB": Sz * B, "SxB": Sx * B, "psi0B": (s0 - 1) * B}
def powers(O, kmax):
    Fk = [O]
    for _ in range(kmax): Fk.append(Ad(Fk[-1]))
    return Fk
def main():
    rd, grp, t0, out = sys.argv[1], sys.argv[2], time.time(), {}
    if grp == "pbme_int":     # one C: C^dag (A^dag)^k O, k <= 2 must vanish; k = 3 witness
        for n, O in INT.items():
            Fk = powers(O, 3); out[n] = {f"A{k}C": Cd(Fk[k]) == 0 for k in range(4)}
    elif grp == "pbme_pos":
        for n, O in POS.items(): out[n] = {"C": Cd(O) == 0, "AC": Cd(Ad(O)) == 0}
    elif grp in ("cct_pos", "cct_int_zero"):   # two C: C^dag (A^dag)^k2 C^dag (A^dag)^k1 O for k1 + k2 <= K must vanish
        Ks, objs = (3, POS) if grp == "cct_pos" else (5, INT)
        for n, O in objs.items():
            Fk = powers(O, Ks); res = {}
            for k1 in range(Ks + 1):
                G = Cd(Fk[k1]); Gk = G
                for k2 in range(Ks - k1 + 1):
                    res[f"A{k1}CA{k2}C"] = Cd(Gk) == 0
                    if k2 < Ks - k1: Gk = Ad(Gk)
            out[n] = res
        if grp == "cct_pos":    # witness at length 6: A^4 C C
            out["witness_A4CC"] = {n: Cd(Cd(powers(O, 4)[4])) != 0 for n, O in POS.items()}
    elif grp == "cct_int_witness":  # witness at length 8: A^6 C C for S_z
        out["witness_A6CC_Sz"] = Cd(Cd(powers(Sz, 6)[6])) != 0
    out["seconds"] = round(time.time() - t0, 1)
    Path(rd, f"g09p_p1w_{grp}.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
if __name__ == "__main__": main()
