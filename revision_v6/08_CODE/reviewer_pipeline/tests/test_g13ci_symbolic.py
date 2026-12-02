"""G13-2D-CI Theorem T1-2D (02_ALGORITHMS/G13CI_DERIVATION.md section 1), sympy, exact.  For
H = (|P|^2/2M + V(x, y)) 1 + h(x, y) with V a polynomial of total degree <= 4 and h = A + B x + C y linear (B, C Hermitian, [B, C] != 0
allowed), the exact partial-Wigner (matrix Moyal) generator equals the QCLE generator plus
    -(hbar^2/24) sum_{jkl} d^3V/dR_j dR_k dR_l  d^3 rho/dP_j dP_k dP_l      (no other term);
for G13-2D-CI (V = beta (x^2-a^2)^2 + M w_y^2 y^2/2, h = kappa x sz + lambda y sx) this is -(hbar^2/24) 24 beta x d_Px^3 rho.
Noncommuting forces give no non-QCLE term; a quadratic coupling (h_2 xy) does.  rho is a generic 2x2 matrix of functions of
(x, y, Px, Py); the matrix order of every product is kept."""
import itertools
import sympy as sp

x, y, Px, Py = sp.symbols("x y P_x P_y", real=True)
R, P = (x, y), (Px, Py)
hb, M, beta, a, wy = sp.symbols("hbar M beta a omega_y", positive=True)
kap, lam = sp.symbols("kappa lambda", real=True)
rho = sp.Matrix(2, 2, lambda i, j: sp.Function(f"f{i}{j}")(x, y, Px, Py))
I2 = sp.eye(2); sx = sp.Matrix([[0, 1], [1, 0]]); sy = sp.Matrix([[0, -sp.I], [sp.I, 0]]); sz = sp.Matrix([[1, 0], [0, -1]])


def herm(name):
    s = sp.symbols(f"{name}0:4", real=True); return sp.Matrix([[s[0], s[1] + sp.I * s[2]], [s[1] - sp.I * s[2], s[3]]])


def _d(X, o):
    """o = (n_x, n_y, n_Px, n_Py)."""
    if not any(o): return X
    args = [v for v, n in zip((x, y, Px, Py), o) for _ in range(n)]
    return X.applyfunc(lambda e: sp.diff(e, *args))


def star(X, Y, N=5):
    """Matrix Moyal product X * exp(i hbar/2 sum_j (<-d_Rj ->d_Pj - <-d_Pj ->d_Rj)) Y, truncated at order N (exact for deg H <= N-1)."""
    out = sp.zeros(2, 2)
    for n in range(N + 1):
        for k in itertools.product(range(n + 1), repeat=4):
            if sum(k) != n: continue
            n1, n2, n3, n4 = k                       # a_x^n1 (-b_x)^n2 a_y^n3 (-b_y)^n4
            c = (sp.I * hb / 2) ** n / sp.factorial(n) * sp.factorial(n) / (sp.factorial(n1) * sp.factorial(n2) * sp.factorial(n3) * sp.factorial(n4))
            out += c * (-1) ** (n2 + n4) * (_d(X, (n1, n3, n2, n4)) * _d(Y, (n2, n4, n1, n3)))
    return out


def pb(X, Y):
    return sum((_d(X, tuple(int(i == j) for i in range(2)) + (0, 0)) * _d(Y, (0, 0) + tuple(int(i == j) for i in range(2)))
                - _d(X, (0, 0) + tuple(int(i == j) for i in range(2))) * _d(Y, tuple(int(i == j) for i in range(2)) + (0, 0))
                for j in range(2)), sp.zeros(2, 2))


def generators(V, h):
    H = ((Px ** 2 + Py ** 2) / (2 * M) + V) * I2 + h
    exact = -sp.I / hb * (star(H, rho) - star(rho, H))
    qcle = -sp.I / hb * (H * rho - rho * H) + (pb(H, rho) - pb(rho, H)) / 2
    rem = sp.zeros(2, 2)
    for j, k, l in itertools.product(range(2), repeat=3):
        o = [0, 0]; o[j] += 1; o[k] += 1; o[l] += 1
        rem += -hb ** 2 / 24 * sp.diff(V, *[R[i] for i in (j, k, l)]) * _d(rho, (0, 0, o[0], o[1]))
    return exact, qcle, rem


def _zero(X): return X.applyfunc(sp.expand) == sp.zeros(2, 2)


def test_T1_2D_model():
    V = beta * (x ** 2 - a ** 2) ** 2 + M * wy ** 2 * y ** 2 / 2; h = kap * x * sz + lam * y * sx
    assert _zero(_d(h, (1, 0, 0, 0)) * _d(h, (0, 1, 0, 0)) - _d(h, (0, 1, 0, 0)) * _d(h, (1, 0, 0, 0)) - 2 * sp.I * kap * lam * sy)
    exact, qcle, rem = generators(V, h)
    assert _zero(rem + hb ** 2 * beta * x * _d(rho, (0, 0, 3, 0)))   # rem = -(hbar^2/24) 24 beta x d_Px^3 rho
    assert _zero(exact - qcle - rem)
    assert not _zero(exact - qcle)
    return {"model": "G13-2D-CI", "residual": "0 (exact)", "remainder": "-hbar^2 beta x d_Px^3 rho", "commutator": "2 i kappa lambda sigma_y"}


def test_T1_2D_general_quartic_linear_noncommuting_h():
    c = sp.symbols("c0:15", real=True); mons = [x ** i * y ** j for i in range(5) for j in range(5 - i)]
    V = sum(ci * m for ci, m in zip(c, mons)); h = herm("A") + herm("B") * x + herm("C") * y
    exact, qcle, rem = generators(V, h)
    assert _zero(exact - qcle - rem)
    return {"general": "deg V <= 4 (15 monomials), generic Hermitian A + B x + C y", "residual": "0 (exact)"}


def test_T1_2D_harmonic_control_exact():
    wx = sp.symbols("omega_x", positive=True)
    V = M * wx ** 2 * x ** 2 / 2 + M * wy ** 2 * y ** 2 / 2; h = kap * x * sz + lam * y * sx
    exact, qcle, _ = generators(V, h)
    assert _zero(exact - qcle)
    return {"harmonic_control": "QCLE exact"}


def test_T1_2D_converse_bilinear_h():
    Q = herm("Q"); V = beta * (x ** 2 - a ** 2) ** 2; h = kap * x * sz + lam * y * sx + Q * x * y
    exact, qcle, rem = generators(V, h)
    extra = sp.I * hb / 4 * (Q * _d(rho, (0, 0, 1, 1)) - _d(rho, (0, 0, 1, 1)) * Q)
    assert not _zero(exact - qcle - rem)
    assert _zero(exact - qcle - rem - extra)
    return {"converse": "h_2 x y adds +(i hbar/4)[Q, d_Px d_Py rho]"}


if __name__ == "__main__":
    import time
    for f in (test_T1_2D_model, test_T1_2D_harmonic_control_exact, test_T1_2D_converse_bilinear_h, test_T1_2D_general_quartic_linear_noncommuting_h):
        t0 = time.time(); print(f.__name__, f(), f"{time.time() - t0:.1f} s", flush=True)
