"""G09-P shared symbolic definitions (reduced two-level variables): models A, B, NL; A^dagger; reduced C^dagger (Eq. 28);
exact expectation over rho0 = phi p_{|1><1|} W with W the coherent-state Wigner function (R0, P0) = (1, 1/2)."""
import functools, math
import mpmath as mp, sympy as sp
mp.mp.dps = 40
s0, Sx, Sy, Sz, R, P = sp.symbols("s0 Sx Sy Sz R P", real=True); XP = sp.Symbol("XP")   # XP = exp(iP)
SV = [s0, Sx, Sy, Sz]; ALLV = SV + [R, P]
Q_ = sp.Rational
PAR = dict(M=1, w=1, c1=Q_(3, 10), g=Q_(3, 5), eps=Q_(1, 5), De=Q_(2, 5), al=Q_(1, 20), be=Q_(1, 100), R0=1, P0=Q_(1, 2))
SIG = [sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
def model(kind, p=PAR):
    c1, g, eps, De, al, be, w, M = (p[k] for k in ("c1", "g", "eps", "De", "al", "be", "w", "M"))
    if kind == "A": h0, b, V = c1 * R, sp.Matrix([De, 0, g * R + eps]), w**2 * M * R**2 / 2
    elif kind == "B": h0, b, V = 0 * R, sp.Matrix([De, 0, g * R + eps]), w**2 * M * R**2 / 2 + c1 * R
    elif kind == "NL": h0, b, V = 0 * R, sp.Matrix([De, 0, g * R + eps + al * R**2]), w**2 * M * R**2 / 2 + be * R**4
    else: raise ValueError(kind)
    return h0, b, V, M
class Ops:
    def __init__(self, kind):
        h0, b, V, M = model(kind); S = sp.Matrix([Sx, Sy, Sz]); mu0, mu = sp.diff(h0, R), b.diff(R)
        self.f = [0, *(2 * b.cross(S)), P / M, -sp.diff(V, R) - mu0 * (s0 - 1) - mu.dot(S)]
        hp = mu0 * SIG[0] + sum((mu[i] * SIG[i + 1] for i in range(3)), sp.zeros(2))
        self.Q = [[sp.expand(sum(((SIG[a] * hp * SIG[c] + SIG[c] * hp * SIG[a]) * SIG[e]).trace() * SV[e] for e in range(4))) for c in range(4)] for a in range(4)]
        self.tau = [sp.expand(2 * (hp * SIG[a]).trace()) for a in range(4)]
    def Ad(self, U): return sp.expand(sum(fi * sp.diff(U, x) for fi, x in zip(self.f, ALLV) if fi != 0))
    def Cd(self, U):
        inner = sp.Rational(1, 4) * sum(self.Q[a][c] * sp.diff(U, SV[a], SV[c]) for a in range(4) for c in range(4) if self.Q[a][c] != 0) \
            + sp.Rational(1, 2) * sum(self.tau[a] * sp.diff(U, SV[a]) for a in range(4) if self.tau[a] != 0)
        return sp.expand(sp.Rational(1, 4) * sp.diff(inner, P))
PSI = {"Sz": Sz, "Sx": Sx, "Sy": Sy, "psi0": s0 - 1, "psi4": 4 * (s0 + Sz)**2 - 16 * (s0 + Sz) + 8}
BF = {"1": sp.Integer(1), "R": R, "cosP": sp.cos(P), "sinP": sp.sin(P), "P2": P**2}
OBS = ["Sz*1", "Sx*1", "Sy*1", "psi0*1", "Sz*R", "psi0*R", "Sz*cosP", "Sz*sinP", "psi0*cosP", "psi0*sinP", "psi4*P2"]
def obs(name): a, b = name.split("*"); return PSI[a] * BF[b]
@functools.lru_cache(maxsize=None)
def el_moment(a, b, c, d):
    """E_phi[(4 n1 - 1) s0^a Sx^b Sy^c Sz^d] exactly (n_k ~ Exp(rate 2), uniform relative phase)."""
    if b % 2 or c % 2: return sp.Integer(0)
    n1, n2 = sp.symbols("n1 n2"); df = lambda k: sp.factorial2(k - 1) if k > 0 else 1
    th = sp.Rational(df(b) * df(c), sp.factorial2(b + c) if b + c > 0 else 1)
    pol = sp.Poly(sp.expand((4 * n1 - 1) * (n1 + n2)**a * (n1 - n2)**d * (4 * n1 * n2)**((b + c) // 2)), n1, n2)
    return th * sum(co * sp.factorial(i) / 2**i * sp.factorial(j) / 2**j for (i, j), co in pol.terms())
@functools.lru_cache(maxsize=None)
def r_moment(i):
    R0 = PAR["R0"]; return sum(sp.binomial(i, j) * R0**(i - j) * (sp.factorial2(j - 1) * sp.Rational(1, 2)**(j // 2) if j % 2 == 0 else 0) for j in range(i + 1))
@functools.lru_cache(maxsize=None)
def p_moment(j, k):
    """E[P^j e^{ikP}], P ~ N(P0, 1/2), as an mpmath complex."""
    kap = sp.Symbol("kap"); gfun = sp.exp(sp.I * kap * PAR["P0"] - kap**2 / 4)
    val = ((-sp.I)**j * sp.diff(gfun, kap, j)).subs(kap, k)
    return mp.mpc(sp.N(sp.re(val), 45), sp.N(sp.im(val), 45))
def expect(expr, K=16):
    """<expr, rho0> for a polynomial in (s, R, P, cos P, sin P)."""
    e = sp.expand(expr.subs({sp.cos(P): (XP + 1 / XP) / 2, sp.sin(P): (XP - 1 / XP) / (2 * sp.I)}) * XP**K)
    if e == 0: return mp.mpf(0)
    pol = sp.Poly(e, *ALLV, XP, domain="QQ_I"); tot = mp.mpc(0)
    for (a, b, c, d, i, j, k), co in pol.terms():
        em = el_moment(a, b, c, d)
        if em == 0: continue
        co = sp.sympify(co.as_expr() if hasattr(co, "as_expr") else co)
        cc = mp.mpc(sp.N(sp.re(co), 45), sp.N(sp.im(co), 45))
        tot += cc * mp.mpf(sp.N(em * r_moment(i), 45)) * p_moment(j, k - K)
    return tot
