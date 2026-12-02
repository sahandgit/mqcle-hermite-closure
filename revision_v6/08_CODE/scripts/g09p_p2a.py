#!/usr/bin/env python3
"""G09-P P2a/P2b: partition algebra (A: h0 = c1 R, B: traceless h, scalar c1 R in V) and Eqs. (34)-(37) with the a2
coefficients of psi_I B(P).  Usage: g09p_p2a.py RUN_DIR"""
import json, math, sys, time
from pathlib import Path
import sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g09p_p1a import realform, p_of, D, zvars, model
ROOT = Path(__file__).resolve().parents[2]
R, P = sp.symbols("R P", real=True)
M, w, c1, g, eps, De = sp.symbols("M omega c1 g epsilon Delta", positive=True)
SZ, SX = sp.Matrix([[1, 0], [0, -1]]), sp.Matrix([[0, 1], [1, 0]])
def part(kind):
    hb = (g * R + eps) * SZ + De * SX
    return (c1 * R * sp.eye(2) + hb, M * w**2 * R**2 / 2) if kind == "A" else (hb, M * w**2 * R**2 / 2 + c1 * R)
def gens(kind):
    z = zvars(2); h, V = part(kind); HH = realform(h); HHp = HH.diff(R); zz = sp.Matrix(z)
    J = sp.Matrix(sp.BlockMatrix([[sp.zeros(2), sp.eye(2)], [-sp.eye(2), sp.zeros(2)]]))
    fz = J * HH * zz; fP = -sp.diff(V, R) - sp.Rational(1, 4) * ((zz.T * HHp * zz)[0, 0] - HHp.trace())
    A = lambda q: sp.expand(-(sum(fz[i] * sp.diff(q, z[i]) for i in range(4)) + P / M * sp.diff(q, R) + fP * sp.diff(q, P)))
    C = lambda q: sp.expand(sum(-sp.Rational(1, 4) * HHp[i, k] * D(D(sp.diff(q, P), z[k]), z[i]) for i in range(4) for k in range(4) if HHp[i, k] != 0))
    Lq = lambda r: (-sp.I * (h * r - r * h) - P / M * r.diff(R) + ((sp.diff(V, R) * sp.eye(2) + h.diff(R)) * r.diff(P) + r.diff(P) * (sp.diff(V, R) * sp.eye(2) + h.diff(R))) / 2).applyfunc(sp.expand)
    return z, A, C, Lq
def main():
    t0, out = time.time(), {}
    _, _, rho = model(2); z = zvars(2); q = p_of(rho, z, 2)
    zA, AA, CA, LA = gens("A"); zB, AB, CB, LB = gens("B")
    out["P2a"] = {"qcle_generators_equal": (LA(rho) - LB(rho)).applyfunc(sp.simplify) == sp.zeros(2),
                  "L_A_eq_L_B_on_physical": sp.expand(AA(q) + CA(q) - AB(q) - CB(q)) == 0,
                  "A_A_ne_A_B_on_physical": sp.expand(AA(q) - AB(q)) != 0, "C_A_ne_C_B_on_physical": sp.expand(CA(q) - CB(q)) != 0,
                  "L_A_physical_is_QCLE": sp.expand(AA(q) + CA(q) - p_of(LA(rho), z, 2)) == 0}
    # P2b: closed forms vs the independent word expansion of P1g
    c1v, gv, R0, P0 = 0.3, 0.6, 1.0, 0.5; e = math.exp(-0.25)
    EB = {"cosP": e * math.cos(P0), "sinP": e * math.sin(P0)}
    EdB = {"1": 0.0, "R": 0.0, "cosP": -e * math.sin(P0), "sinP": e * math.cos(P0)}
    trh = {"A": {"Sz": 2 * gv, "Sx": 0.0, "Sy": 0.0, "psi0": 2 * c1v}, "B": {"Sz": 2 * gv, "Sx": 0.0, "Sy": 0.0, "psi0": 0.0}}
    a2c = {"A": 0.5 * c1v * R0 + 1.25 * c1v**2 + c1v * gv + 0.75 * gv**2, "B": 0.75 * gv**2}
    src = {"A": "runs/S20261115-04_G09P_P1g_A_r2/g09p_p1g_A.json", "B": "runs/S20261115-04_G09P_P1g_B/g09p_p1g_B.json"}
    rows, worst = [], 0.0
    for kind in "AB":
        d = json.loads((ROOT / src[kind]).read_text())["obs"]
        for k, v in d.items():
            ps, b = k.split("*")
            if ps == "psi4": continue
            a1 = 0.25 * trh[kind][ps] * EdB[b]; dev = abs(v["pbme"]["1"] - a1); worst = max(worst, dev)
            rows.append([kind, k, "a1", v["pbme"]["1"], a1, dev])
            if ps == "psi0" and b in EB:
                a2 = a2c[kind] * EB[b]; dev = abs(v["pbme"]["2"] - a2); worst = max(worst, dev); rows.append([kind, k, "a2", v["pbme"]["2"], a2, dev])
    out["P2b"] = {"rows": rows, "max_abs_dev": worst,
                  "eq36": {"a1A_cosP": -(c1v / 2) * e * math.sin(P0), "a1B_cosP": 0.0}, "eq37": -(gv / 2) * e * math.sin(P0),
                  "eq34": "P1c (runs/S20261115-04_G09P_P1a_r2): 1, 1, 3/2"}
    out["seconds"] = round(time.time() - t0, 1)
    out["PASS_P2a_P2b"] = bool(all(out["P2a"].values()) and worst <= 1e-12)
    Path(sys.argv[1], "g09p_p2a.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"P2a": out["P2a"], "P2b_max_abs_dev": worst, "n_rows": len(rows), "PASS": out["PASS_P2a_P2b"], "s": out["seconds"]}))
if __name__ == "__main__": main()
