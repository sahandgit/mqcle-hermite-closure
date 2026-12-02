r"""Certified Chebyshev-Bessel action of exp(tau Lbar) for a real skew Lbar, in real arithmetic.

Jacobi-Anger with Z = -i Lbar / Lambda (Hermitian, spectrum in [-1,1]) and z = tau Lambda:

    exp(tau Lbar) = J_0(z) I + 2 sum_{l>=1} i^l J_l(z) T_l(Z).

Put X = Lbar/Lambda (real skew) and C_l = i^l T_l(-i X).  From
T_{l+1} = 2 y T_l - T_{l-1}:

    C_0 = I,  C_1 = X,  C_{l+1} = 2 X C_l + C_{l-1},

all real.  ||C_l||_2 = ||T_l(Z)||_2 <= 1, so the degree-m truncation W_m obeys

    ||exp(tau Lbar) - W_m||_2 <= delta_m(z) = 2 sum_{l>m} |J_l(z)|,

evaluated as an exact finite sum up to a cap plus the majorant
|J_l(z)| <= (|z|/2)^l / l!, whose tail is 2 e^{|z|/2} P[Poisson(|z|/2) > cap].

Trace-exact variant.  If the input is supported at least m graph hops from the
domain boundary, the trace functional t obeys t(X^k v) = 0 for 1 <= k <= m, so
t(W_m v) = [J_0 + 2 sum_{1<=k<=m/2} J_{2k}] t(v) = (1 - 2 sum_{k>m/2} J_{2k}) t(v).
Replacing J_0 by 1 - 2 sum_{1<=k<=m/2} J_{2k} makes t(W_m v) = t(v) exactly
(roundoff only) at the price ||W'_m - exp|| <= 2 delta_m.  Equivalently the
polynomial is exact at the eigenvalue 0 of the generator.
"""
from __future__ import annotations

import numpy as np
from scipy.special import jv
from scipy.stats import poisson

__all__ = ["bessel_tail", "choose_degree", "cheb_coefficients", "cheb_expm_skew"]


def _cap(z: float, m: int) -> int:
    return int(max(64, m + 64, np.ceil(3 * abs(z) + 80)))


def bessel_tail(z: float, m: int) -> float:
    """Certified upper bound for 2 sum_{l>m} |J_l(z)| (real z)."""
    cap = _cap(z, m)
    a = abs(z) / 2.0
    far = float(2.0 * np.exp(a) * poisson.sf(cap, a))
    near = float(2.0 * np.sum(np.abs(jv(np.arange(m + 1, cap + 1), z))))
    return near + far


def choose_degree(z: float, tol: float) -> tuple[int, float]:
    """Smallest m with certified tail <= tol.

    delta_m is non-increasing in m (it drops nonnegative terms), so one reversed
    cumulative sum up to the cap, plus the cap majorant, gives every delta_m.
    """
    if tol <= 0:
        raise ValueError("tol must be positive")
    cap = _cap(z, 0)
    a = abs(z) / 2.0
    far = float(2.0 * np.exp(a) * poisson.sf(cap, a))
    j = np.abs(jv(np.arange(cap + 1), z))
    # tail[m] = 2 sum_{l=m+1}^{cap} |J_l| + far
    tail = 2.0 * (np.cumsum(j[::-1])[::-1] - j) + far
    ok = np.nonzero(tail <= tol)[0]
    if ok.size == 0:
        raise RuntimeError("choose_degree: tolerance below the cap majorant; raise the cap")
    m = int(ok[0])
    return m, float(bessel_tail(z, m))


def cheb_coefficients(z: float, m: int, trace_exact: bool = False) -> np.ndarray:
    """Coefficients a_l with W_m = sum_l a_l C_l: a_0 = J_0, a_l = 2 J_l."""
    a = jv(np.arange(m + 1), z).astype(float)
    a[1:] *= 2.0
    if trace_exact:
        a[0] = 1.0 - np.sum(a[2::2])
    return a


def cheb_expm_skew(apply_X, v: np.ndarray, z: float, m: int, trace_exact: bool = False,
                   out_terms: list | None = None) -> np.ndarray:
    """W_m v with the real recurrence; apply_X(w) must return X w = Lbar w / Lambda."""
    a = cheb_coefficients(z, m, trace_exact)
    c_prev = np.array(v, dtype=float, copy=True)
    res = a[0] * c_prev
    if m == 0:
        return res
    c_cur = apply_X(c_prev)
    res += a[1] * c_cur
    for l in range(2, m + 1):
        c_next = 2.0 * apply_X(c_cur) + c_prev
        res += a[l] * c_next
        c_prev, c_cur = c_cur, c_next
        if out_terms is not None:
            out_terms.append(float(np.linalg.norm(c_next)))
    return res
