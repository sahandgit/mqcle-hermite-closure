"""G13-DW Theorem T1 (02_ALGORITHMS/G13DW_DERIVATION.md section 1), sympy: for H = (P^2/2M + V)1 + h with deg V <= 4 and h linear in R the
exact partial-Wigner generator equals L_QCLE - (hbar^2/24) V''' d_P^3 (no other term); with h_2 R^2 in h an extra +(i hbar/4)[h_2, d_P^2 rho]
appears.  rho is a generic 2x2 matrix of functions of (R, P); the matrix order of every product is kept."""
import sympy as sp

R, P = sp.symbols("R P", real=True)
hb, M = sp.symbols("hbar M", positive=True)
c = sp.symbols("c0:5", real=True)
A = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"a{min(i, j)}{max(i, j)}", real=True))
B = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"b{min(i, j)}{max(i, j)}", real=True))
Q = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"q{min(i, j)}{max(i, j)}", real=True))
rho = sp.Matrix(2, 2, lambda i, j: sp.Function(f"f{i}{j}")(R, P))
I2 = sp.eye(2)


def _d(X, nR, nP):
    return X.applyfunc(lambda e: sp.diff(e, R, nR, P, nP) if (nR or nP) else e)


def star(X, Y, N=7):
    out = sp.zeros(2, 2)
    for n in range(N + 1):
        for k in range(n + 1):
            out += (sp.I * hb / 2) ** n / sp.factorial(n) * sp.binomial(n, k) * (-1) ** k * (_d(X, n - k, k) * _d(Y, k, n - k))
    return out


def pb(X, Y):
    return _d(X, 1, 0) * _d(Y, 0, 1) - _d(X, 0, 1) * _d(Y, 1, 0)


def _parts(h):
    V = sum(c[i] * R ** i for i in range(5)); H = (P ** 2 / (2 * M) + V) * I2 + h
    exact = -sp.I / hb * (star(H, rho) - star(rho, H))
    qcle = -sp.I / hb * (H * rho - rho * H) + (pb(H, rho) - pb(rho, H)) / 2
    rem = -hb ** 2 / 24 * sp.diff(V, R, 3) * _d(rho, 0, 3)
    return exact, qcle, rem


def test_T1_exact_remainder_linear_h():
    exact, qcle, rem = _parts(A + B * R)
    D = (exact - qcle - rem).applyfunc(sp.expand)
    assert D == sp.zeros(2, 2), D
    nz = (exact - qcle).applyfunc(sp.expand)
    assert nz != sp.zeros(2, 2)                      # the remainder is really there for c3, c4 != 0
    return {"terms_checked": "Moyal orders n <= 7", "residual": "0 (exact)"}


def test_T1_converse_quadratic_h():
    exact, qcle, rem = _parts(A + B * R + Q * R ** 2)
    extra = sp.I * hb / 4 * (Q * _d(rho, 0, 2) - _d(rho, 0, 2) * Q)
    D = (exact - qcle - rem - extra).applyfunc(sp.expand)
    assert D == sp.zeros(2, 2), D
    return {"extra_term": "+(i hbar/4)[h2, d_P^2 rho] verified"}


def test_T1_control_harmonic_exact():
    V = c[0] + c[2] * R ** 2; H = (P ** 2 / (2 * M) + V) * I2 + A + B * R
    exact = -sp.I / hb * (star(H, rho) - star(rho, H)); qcle = -sp.I / hb * (H * rho - rho * H) + (pb(H, rho) - pb(rho, H)) / 2
    assert (exact - qcle).applyfunc(sp.expand) == sp.zeros(2, 2)
    return {"harmonic_control": "QCLE exact"}


if __name__ == "__main__":
    import time
    for f in (test_T1_exact_remainder_linear_h, test_T1_converse_quadratic_h, test_T1_control_harmonic_exact):
        t0 = time.time(); print(f.__name__, f(), f"{time.time() - t0:.1f} s")
