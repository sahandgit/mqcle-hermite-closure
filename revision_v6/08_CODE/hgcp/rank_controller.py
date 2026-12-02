r"""V6-G08: Hermite rank-based representation decision for the frozen-R force substep.

Decision only: translation-mode propagation is G09.  Here a reduced candidate is *evaluated*
(certified error bound, modelled cost); when a trajectory needs its action, it is emulated by the
G06 Chebyshev propagator applied to the reduced generator L_{F_r} (exact reduced dynamics on the
same DG space, not a translation implementation).

Pauli coordinates, A(q) = [[0, q^T], [q, 0]], G_j(F) = a_j I + A(f_j), F = [f_1 ... f_d] (3 x d).
 (E1) A(q)^3 = |q|^2 A(q); spec A(q) = {+|q|, -|q|, 0, 0}; ||A(q)||_2 = |q|.
 (E2) [G_i, G_j] = [[0, 0], [0, f_i f_j^T - f_j f_i^T]],  ||[G_i, G_j]||_2 = |f_i x f_j|
      (= s_1 s_2 for d = 2); all G_j commute  <=>  rank F <= 1.
 (E3) F = s u w^T (|u| = |w| = 1):  G_j = a_j I + s w_j A(u).  With the spectral projectors of A(u),
      P_+ = (A^2 + A)/2, P_- = (A^2 - A)/2, P_0 = I - A^2,
      exp(t sum_j G_j d_j) = sum_{l = +1, -1, 0} P_l (x) exp(t g_l . grad),  g_l = a + l s w.
      rank F = 0: a single translation, g = a.
 (E4) continuum symbol, Asym(F, k) = (a.k) I + A(F k):
      ||e^{i t Asym(F,k)} - e^{i t Asym(F_r,k)}||_2 <= t |(F - F_r) k|          (Duhamel, unitary factors)
 (E5) DG, M = I: L_F = sum_j G_j(F) (x) S_j is skew for every F, so
      ||e^{t L_F} - e^{t L_{F_r}}||_2 <= t ||L_F - L_{F_r}||_2 <= t Q(F - F_r),
      Q(D) = sqrt(sum_r gamma_r (sum_j |w_rj| sigma_j)^2), D^T D = sum_r gamma_r w_r w_r^T,
      sigma_j = 2 rho(p_max) / h_j^min >= ||S_j||_2  (G06 Cor. 3).
 (E6) state-dependent (proved): ||(e^{t L_F} - e^{t L_{F_r}}) v||
      <= t ||dL v|| + (t^2 / 2) ||dL|| ||L_{F_r} v||,   dL = L_F - L_{F_r}.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .chebyshev import cheb_expm_skew, choose_degree
from .dg import ForceOperator, pauli_force_matrices, reference_symbol_norm

__all__ = ["A_of", "svd_force", "truncate", "numerical_rank", "commutator_norms", "channel_projectors",
           "translation_channels", "symbol_propagator", "channel_symbol", "sigma_bounds", "q_bound",
           "CostModel", "decide", "propagate"]


def A_of(q) -> np.ndarray:
    q = np.asarray(q, float)
    A = np.zeros((4, 4))
    A[0, 1:] = q
    A[1:, 0] = q
    return A


def svd_force(F):
    return np.linalg.svd(np.asarray(F, float), full_matrices=False)


def truncate(F, r: int) -> np.ndarray:
    U, s, Wt = svd_force(F)
    r = int(min(r, s.size))
    return (U[:, :r] * s[:r]) @ Wt[:r]


def numerical_rank(s, rtol=1e-12, atol=1e-14) -> int:
    s = np.asarray(s, float)
    if s.size == 0 or s[0] <= atol:
        return 0
    return int(np.sum(s > rtol * s[0]))


def commutator_norms(F) -> np.ndarray:
    F = np.asarray(F, float)
    d = F.shape[1]
    return np.array([np.linalg.norm(np.cross(F[:, i], F[:, j])) for i in range(d) for j in range(i + 1, d)])


def channel_projectors(u) -> dict:
    u = np.asarray(u, float)
    A = A_of(u / np.linalg.norm(u))
    A2 = A @ A
    return {+1: 0.5 * (A2 + A), -1: 0.5 * (A2 - A), 0: np.eye(4) - A2}


def translation_channels(F, a, rtol=1e-12):
    """Exact channels (P_l, g_l) of a rank <= 1 force (E3); raises for numerical rank >= 2."""
    U, s, Wt = svd_force(F)
    a = np.asarray(a, float)
    r = numerical_rank(s, rtol)
    if r >= 2:
        raise ValueError(f"rank {r} force has no exact translation channels")
    if r == 0:
        return [(np.eye(4), a.copy())]
    P = channel_projectors(U[:, 0])
    return [(P[l], a + l * s[0] * Wt[0]) for l in (+1, -1, 0)]


def symbol_propagator(F, a, k, t) -> np.ndarray:
    """Closed form e^{i t Asym(F,k)} (E1)."""
    F, k = np.asarray(F, float), np.asarray(k, float)
    q = F @ k
    n = np.linalg.norm(q)
    A = A_of(q)
    S = t * np.sinc(t * n / np.pi)
    C = -0.5 * t * t * np.sinc(t * n / (2 * np.pi)) ** 2
    return np.exp(1j * t * float(np.dot(a, k))) * (np.eye(4) + 1j * S * A + C * (A @ A))


def channel_symbol(F, a, k, t) -> np.ndarray:
    return sum(P * np.exp(1j * t * float(np.dot(g, k))) for P, g in translation_channels(F, a))


def sigma_bounds(space) -> np.ndarray:
    g = space.geo
    rho = reference_symbol_norm(int(g["p"].max()))
    return np.array([2.0 * rho / float(g["hx"].min()), 2.0 * rho / float(g["hy"].min())])


def q_bound(D, sig) -> float:
    """Certified ||sum_j A(d_j) (x) S_j||_2 for ||S_j||_2 <= sig_j (E5)."""
    D = np.asarray(D, float)
    gam, Wv = np.linalg.eigh(D.T @ D)
    gam = np.clip(gam, 0.0, None)
    return float(np.sqrt(np.sum(gam * (np.abs(Wv).T @ np.asarray(sig, float)) ** 2)))


def op_work(op) -> int:
    return op.ncomp * sum(Sj.nnz for Sj in op.S)


@dataclass
class CostModel:
    """Expected cost in seconds.  Wave: measured t_unit per (nonzero x component) per application,
    times (m+1) certified Chebyshev applications.  Translation and switching: MODELS (G09/G10 calibrate):
    trans_factor * n_fields * sum_K (p_K+1)^4 * t_unit per step (semi-Lagrangian projection),
    switch_factor * 4 * sum_K (p_K+1)^4 * t_unit per change between the DG-wave and channel forms."""
    t_unit: float
    trans_factor: float = 2.0
    switch_factor: float = 2.0
    cheb_tol: float = 1e-12

    def wave(self, op, tau):
        m, tail = choose_degree(tau * op.certified_lambda(), self.cheb_tol)
        return m, tail, (m + 1) * op_work(op) * self.t_unit

    def _leafwork(self, space):
        return float(np.sum((space.p + 1.0) ** 4)) * self.t_unit

    def translate(self, space, n_fields=4):
        return self.trans_factor * n_fields * self._leafwork(space)

    def switch(self, space):
        return self.switch_factor * 4 * self._leafwork(space)


def _family(name):
    return "wave" if name == "wave" else "channels"


def decide(F, a, space, S_list, v, tau, budget, cost: CostModel, prev="wave", mode="certify",
           rtol=1e-12, use_state=True, degeneracy_tol=1e-6):
    """Choose 'wave', 'translate_r0' or 'translate_r1' for one step of size tau.

    Admissibility uses certified bounds (E5, E6) in mode 'certify'.  In mode 'predict' the first-order
    estimate tau ||dL v|| (NOT certified) is used to accept, the certified bound is evaluated afterwards,
    and a failure is recorded as a rejection with rollback to the wave propagator.
    """
    t0 = time.perf_counter()
    F, a = np.asarray(F, float), np.asarray(a, float)
    U, s, Wt = svd_force(F)
    rank = numerical_rank(s, rtol)
    sig = sigma_bounds(space)
    nv = float(np.linalg.norm(v))
    op_full = ForceOperator.on_space(space, S_list, pauli_force_matrices(F, a))
    m_w, tail, c_w = cost.wave(op_full, tau)
    rec = {"singular_values": s.tolist(), "rank": rank, "commutator": commutator_norms(F).tolist(),
           "degenerate": bool(s.size > 1 and s[0] > 0 and (s[0] - s[1]) <= degeneracy_tol * s[0]),
           "budget": budget, "mode": mode, "prev": prev, "applies_overhead": 0}
    cands = [{"name": "wave", "eta_cert": 2.0 * tail * nv, "eta_pred": 2.0 * tail * nv, "m": m_w,
              "cost": c_w + (cost.switch(space) if _family(prev) != "wave" else 0.0)}]
    for r in (0, 1):
        D = F - truncate(F, r)
        q = q_bound(D, sig)
        eta_op = tau * q * nv
        eta_st = eta_pred = eta_op
        if use_state and q > 0.0:
            dL = ForceOperator.on_space(space, S_list, pauli_force_matrices(D, np.zeros_like(a)))
            Lr = ForceOperator.on_space(space, S_list, pauli_force_matrices(truncate(F, r), a))
            nd = float(np.linalg.norm(dL.apply(v)))
            eta_pred = tau * nd
            eta_st = tau * nd + 0.5 * tau * tau * q * float(np.linalg.norm(Lr.apply(v)))
            rec["applies_overhead"] += 2
        cands.append({"name": f"translate_r{r}", "eta_op": eta_op, "eta_state": eta_st,
                      "eta_cert": min(eta_op, eta_st), "eta_pred": eta_pred, "q_bound": q,
                      "cost": cost.translate(space) + (cost.switch(space) if _family(prev) == "wave" else 0.0)})
    key = "eta_cert" if mode == "certify" else "eta_pred"
    for c in cands:
        c["admissible"] = bool(c[key] <= budget) or c["name"] == "wave"
    chosen = min((c for c in cands if c["admissible"]), key=lambda c: (c["cost"], c["name"] != "wave"))
    rec["rejected"] = None
    if mode == "predict" and chosen["name"] != "wave" and chosen["eta_cert"] > budget:
        rec["rejected"] = {"name": chosen["name"], "eta_cert": chosen["eta_cert"], "eta_pred": chosen["eta_pred"]}
        chosen = cands[0]
    best_err = min(cands[1:], key=lambda c: c["eta_cert"])
    rec["reason"] = ("certified-admissible and cheapest" if chosen["name"] != "wave" else
                     ("rollback after certification failure" if rec["rejected"] else
                      ("reduced candidate admissible but not cheaper" if best_err["eta_cert"] <= budget
                       else "no reduced candidate within budget")))
    rec["candidates"] = cands
    rec["choice"] = chosen["name"]
    rec["F_used"] = (F if chosen["name"] == "wave" else truncate(F, int(chosen["name"][-1]))).tolist()
    rec["eta_cert_choice"] = chosen["eta_cert"]
    rec["decision_seconds"] = time.perf_counter() - t0
    return rec


def propagate(space, S_list, F, a, v, tau, tol=1e-12):
    """Certified trace-exact Chebyshev action of exp(tau L_F) (G06); returns (w, eta_cheb, m)."""
    op = ForceOperator.on_space(space, S_list, pauli_force_matrices(np.asarray(F, float), np.asarray(a, float)))
    Lam = op.certified_lambda()
    z = tau * Lam
    m, tail = choose_degree(z, tol)
    w = cheb_expm_skew(lambda V: op.apply(V) / Lam, v, z, m, trace_exact=True)
    return w, 2.0 * tail * float(np.linalg.norm(v)), m
