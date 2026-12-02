#!/usr/bin/env python3
"""G09-P P1i: (1) Eq. (26) by symbolic chain rule; (2) automatic differentiation of the PBME flow with truncated Taylor
arithmetic in (alpha, beta) (independent of the hand-coded Df, D2f, D3f) against the hand-coded jet equations, NL model;
(3) readouts and kappa; (4) effect of omitting D3f; (5) regression of the general runner against G09-O (partition A).
Usage: g09p_p1i.py RUN_DIR"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np, sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgcp.g09p_cct import GModel, f2_nodes, run_cct_general
from hgcp.g09o_cct import Model, ObsEval, OBS, det_nodes, run_cct
EX = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (2, 1)]; IDX = {e: k for k, e in enumerate(EX)}
PAIRS = [(p, q, IDX[(EX[p][0] + EX[q][0], EX[p][1] + EX[q][1])]) for p in range(6) for q in range(6)
         if (EX[p][0] + EX[q][0], EX[p][1] + EX[q][1]) in IDX]
class T:
    """Truncated Taylor number in (alpha, beta): monomials 1, a, b, a^2, ab, a^2 b."""
    __array_priority__ = 1000
    def __init__(self, c): self.c = np.asarray(c, float)
    @staticmethod
    def const(x): return T(np.array([x, 0, 0, 0, 0, 0], float))
    def _o(self, o): return o if isinstance(o, T) else T.const(o)
    def __add__(self, o): o = self._o(o); return T(self.c + (o.c if o.c.ndim == self.c.ndim else o.c[:, None]))
    __radd__ = __add__
    def __sub__(self, o): return self + (-self._o(o))
    def __rsub__(self, o): return (-self) + o
    def __neg__(self): return T(-self.c)
    def __mul__(self, o):
        if not isinstance(o, T): return T(self.c * o)
        out = np.zeros(np.broadcast_shapes(self.c.shape, o.c.shape))
        for p, q, k in PAIRS: out[k] = out[k] + self.c[p] * o.c[q]
        return T(out)
    __rmul__ = __mul__
    def __truediv__(self, x): return T(self.c / x)
def tcos(x):
    d = T(np.concatenate([np.zeros_like(x.c[:1]), x.c[1:]])); c, s = np.cos(x.c[0]), np.sin(x.c[0]); d2 = d * d
    return T(np.concatenate([c[None], np.zeros_like(x.c[1:])])) - s * d - (c / 2) * d2 + (s / 6) * (d2 * d)
def tsin(x):
    d = T(np.concatenate([np.zeros_like(x.c[:1]), x.c[1:]])); c, s = np.cos(x.c[0]), np.sin(x.c[0]); d2 = d * d
    return T(np.concatenate([s[None], np.zeros_like(x.c[1:])])) + c * d - (s / 2) * d2 - (c / 6) * (d2 * d)
def f_T(m, y):
    s0, Sx, Sy, Sz, R, P = y; bz = m.g * R + m.eps + m.al * (R * R); bx = m.D; b1z = m.g + 2 * m.al * R
    Sdot = [2 * (0 * Sz - bz * Sy), 2 * (bz * Sx - bx * Sz), 2 * (bx * Sy - 0 * Sx)]
    Pd = -(m.w**2 * m.M * R + m.Vlin + 4 * m.be * (R * R * R)) - m.h0p * (s0 - 1) - b1z * Sz
    return [0.0 * s0, *Sdot, P / m.M, Pd]
def rk4_T(m, y, tau, h):
    n = max(1, int(round(tau / h))); h = tau / n
    for _ in range(n):
        k1 = f_T(m, y); k2 = f_T(m, [a + (h / 2) * b for a, b in zip(y, k1)]); k3 = f_T(m, [a + (h / 2) * b for a, b in zip(y, k2)])
        k4 = f_T(m, [a + h * b for a, b in zip(y, k3)]); y = [a + (h / 6) * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(y, k1, k2, k3, k4)]
    return y
def obs_T(name, y):
    ps, Bs = name; s0, Sx, Sy, Sz, R, P = y
    psi = {"Sz": Sz, "Sx": Sx, "Sy": Sy, "psi0": s0 - 1, "psi4": 4 * ((s0 + Sz) * (s0 + Sz)) - 16 * (s0 + Sz) + 8}[ps]
    B = {"1": R * 0.0 + 1.0, "R": R, "cosP": tcos(P), "sinP": tsin(P), "P2": P * P}[Bs]
    return psi * B
def jets_hand(m, x, v, tau, h, use_d3=True):
    n = max(1, int(round(tau / h))); h = tau / n; eP = np.zeros_like(x); eP[5] = 1.0
    st = [x.copy(), v.copy(), eP, np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)]
    def F(s):
        X, a, b, aa, ab, aab = s; r = [m.f(X), m.Df(X, a), m.Df(X, b), m.Df(X, aa) + m.D2f(X, a, a), m.Df(X, ab) + m.D2f(X, a, b),
                                       m.Df(X, aab) + m.D2f(X, aa, b) + 2 * m.D2f(X, a, ab)]
        if use_d3: r[5] = r[5] + m.D3f(X, a, a, b)
        return r
    for _ in range(n):
        k1 = F(st); k2 = F([a + h / 2 * b for a, b in zip(st, k1)]); k3 = F([a + h / 2 * b for a, b in zip(st, k2)]); k4 = F([a + h * b for a, b in zip(st, k3)])
        st = [a + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(st, k1, k2, k3, k4)]
    return st
def main():
    t0, out = time.time(), {}
    # (1) Eq. (26)
    al, be = sp.symbols("alpha beta"); xs = sp.symbols("x0:3"); rng = np.random.default_rng(3)
    Ov = sum(sp.Rational(int(rng.integers(-5, 6)), 3) * sp.prod([xi**k for xi, k in zip(xs, mon)]) for mon in itertools.product(range(4), repeat=3) if sum(mon) <= 3)
    J = {k: sp.Matrix(sp.symbols(f"{k}0:3")) for k in ("X0", "Xa", "Xb", "Xaa", "Xab", "Xaab")}
    Xab_ = J["X0"] + al * J["Xa"] + be * J["Xb"] + al**2 / 2 * J["Xaa"] + al * be * J["Xab"] + al**2 * be / 2 * J["Xaab"]
    lhs = sp.diff(Ov.subs(dict(zip(xs, Xab_))), al, 2, be).subs({al: 0, be: 0})
    g1 = [sp.diff(Ov, x) for x in xs]; at0 = dict(zip(xs, J["X0"])); RG = range(3)
    O1 = lambda u: sum(g1[i].subs(at0) * u[i] for i in RG); O2 = lambda u, v: sum(sp.diff(Ov, xs[i], xs[j]).subs(at0) * u[i] * v[j] for i in RG for j in RG)
    O3 = lambda u, v, w: sum(sp.diff(Ov, xs[i], xs[j], xs[k]).subs(at0) * u[i] * v[j] * w[k] for i in RG for j in RG for k in RG)
    rhs = O3(J["Xa"], J["Xa"], J["Xb"]) + O2(J["Xaa"], J["Xb"]) + 2 * O2(J["Xab"], J["Xa"]) + O1(J["Xaab"])
    out["eq26_symbolic"] = sp.expand(lhs - rhs) == 0
    # (2)-(4) AD vs hand-coded jets, NL model
    m = GModel("NL"); y0, _ = f2_nodes(6, 4, 7); pick = np.random.default_rng(11).choice(y0.shape[1], 5, replace=False)
    worst = {"jets": 0.0, "read": 0.0, "kappa": 0.0}; d3_effect = 0.0; t_end, h = 0.8, 0.002
    for s in (0.1, 0.3, 0.6):
        xs_ = jets_hand(m, y0[:, pick], np.zeros((6, 5)), s, h)[0]                      # (6, 5) states at the node
        ev, Vv = np.linalg.eigh(m.Q(xs_).transpose(2, 0, 1)); tauv = m.tau(xs_)          # (5, 4), (5, 4, 4), (4, 5)
        X = np.repeat(xs_, 5, axis=1); V = np.zeros((6, 25))
        for n in range(5):
            for k in range(4): V[0:4, 5 * n + k] = Vv[n][:, k]
            V[0:4, 5 * n + 4] = tauv[:, n]
        yT = [T(np.stack([X[i], V[i], np.full(25, float(i == 5)), *np.zeros((3, 25))])) for i in range(6)]
        yf = rk4_T(m, yT, t_end - s, h); H = jets_hand(m, X, V, t_end - s, h); H0 = jets_hand(m, X, V, t_end - s, h, use_d3=False)
        ad = [np.stack([yf[i].c[k] for i in range(6)]) for k in range(6)]
        pairs = [(ad[1], H[1]), (ad[2], H[2]), (2 * ad[3], H[3]), (ad[4], H[4]), (2 * ad[5], H[5])]
        worst["jets"] = max(worst["jets"], max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in pairs))
        d3_effect = max(d3_effect, float(np.abs(H0[5] - H[5]).max() / np.abs(H[5]).max()))
        lamw = np.zeros(25); istau = np.zeros(25, bool)
        for n in range(5):
            lamw[5 * n:5 * n + 4] = 0.25 * 0.25 * ev[n]; lamw[5 * n + 4] = 0.25 * 0.5; istau[5 * n + 4] = True
        for io, nm in enumerate(OBS):
            oT = obs_T(nm, yf); e = ObsEval(nm[0], nm[1], H[0])
            hand3 = e.ddd(H[1], H[1], H[2]) + e.dd(H[3], H[2]) + 2 * e.dd(H[4], H[1]) + e.d(H[5]); hand2 = e.dd(H[1], H[2]) + e.d(H[4])
            hand = np.where(istau, hand2, hand3); adv = np.where(istau, oT.c[4], 2 * oT.c[5])
            worst["read"] = max(worst["read"], float((np.abs(adv - hand) / np.maximum(np.abs(hand), 1e-12)).max()))
            ka, kh = (lamw * adv).reshape(5, 5).sum(1), (lamw * hand).reshape(5, 5).sum(1)
            worst["kappa"] = max(worst["kappa"], float(np.abs(ka - kh).max() / max(np.abs(kh).max(), 1e-300)))
    out["ad_vs_hand_max_rel"] = worst; out["d3_omission_rel_effect_on_Xaab"] = d3_effect
    # (5) regression, partition A
    yA, _ = det_nodes(5, 8, 7); sub = yA[:, ::163]
    r1, _ = run_cct(Model(), sub, [0.1, 0.4, 0.8], 0.005, hmax=0.4, ngl=8); r2, _ = run_cct_general(GModel("A"), sub, [0.1, 0.4, 0.8], 0.005, hmax=0.4, ngl=8)
    out["regression_A_max_abs"] = float(max(max(np.abs(r1[t]["dO"] - r2[t]["dO"]).max(), np.abs(r1[t]["O"] - r2[t]["O"]).max()) for t in r1))
    out["seconds"] = round(time.time() - t0, 1)
    out["PASS"] = bool(out["eq26_symbolic"] and max(worst.values()) <= 1e-10 and d3_effect >= 1e-6 and out["regression_A_max_abs"] <= 1e-12)
    Path(sys.argv[1], "g09p_p1i.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
if __name__ == "__main__": main()
