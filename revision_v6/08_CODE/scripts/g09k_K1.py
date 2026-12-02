r"""G09-K Stage K1: structural checks of the exact Hermite correction (definitions in S20261114-04_RUNBOOK.md).

(a) physical initial density: B_u (1,0,0,1) = Hermite coefficients of w = z1^2 + z3^2 - 1;
(b) PBME force amplitudes a_x, a_y against the submitted grad_mapping_hamiltonian_R (traceless) and Pdot = -a(z) from the
    submitted pbme_vector_field (mapping variables stationary at R0);
(c) Gaussian-integral matrices A^(j) against ladder algebra (orders <= 6) and against the submitted exact force_matrix plus
    the raising part 1/4 sum D_ab U^{ab} (orders <= 4);
(d) P A Q_{>=6} = 0 and P A Q_4 = P G_H Q_4 (submitted operator on active_modes(2, 4, "even"));
(e) G_H - A_PP acts only on the vacuum column, lands in Ran B_u, and its readout is (1/4)(dh) dP Tr rho_W;
(f) invariance of the vacuum, physical and coherence blocks of V_2 under L_P(k).
Usage: g09k_K1.py RUN_DIR --src SOURCE_ROOT
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from hgcp.g09g_sector import Sector  # noqa: E402
from hgcp.g09k_hcdc import (KAP, LAM, D_mats, F_mat, a_of_z, even_modes, he_poly, moments_gh,  # noqa: E402
                            mult_matrices_gh, mult_matrices_ladder)

SEED = 20261114


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    sec = Sector(a.src)                                    # puts <src>/src on sys.path
    from mqcle.hermite.operator import active_modes, force_matrix, hermite_T_matrices, real_hamiltonian
    from mqcle.mapping import grad_mapping_hamiltonian_R, TraceConvention
    from mqcle.models import TwoStateModel
    from mqcle.pbme import pbme_vector_field
    res = {"spec": "G09-K K1", "host": platform.node(), "numpy": np.__version__, "kappa": KAP, "lambda": LAM}
    rng = np.random.default_rng(SEED)

    # ---- mode orderings
    m2, m4, m6 = even_modes(2), even_modes(4), even_modes(6)
    res["ordering_matches_submitted"] = bool(m2 == [tuple(x) for x in sec.modes]
                                             and m4 == [tuple(x) for x in active_modes(2, 4, "even")]
                                             and m6 == [tuple(x) for x in active_modes(2, 6, "even")])
    # ---- (a)
    # Hermite coefficients of w by Gaussian quadrature: c_n = E[w He_n]/n!  (independent of B_u)
    cw = moments_gh(np.zeros((1, 2)), np.zeros(1), m2, sigma=1.0, nq=24)[0].real
    # independent check of that expansion: sum_n cw_n He_n(z) == w(z) on random points
    zt = rng.normal(size=(1000, 4))
    He = {n: np.ones(len(zt)) for n in m2}
    for n in m2:
        val = np.zeros(len(zt))
        for e, c in he_poly(n).items():
            val += c * np.prod(zt ** np.array(e), axis=1)
        He[n] = val
    w_direct = zt[:, 0] ** 2 + zt[:, 2] ** 2 - 1
    w_herm = sum(cw[i] * He[n] for i, n in enumerate(m2))
    Bu1 = sec.Bu @ np.array([1.0, 0.0, 0.0, 1.0])
    res["a_physical_init"] = {"Bu(1,0,0,1)_minus_w_coeffs": float(np.abs(Bu1 - cw).max()),
                              "w_expansion_check": float(np.abs(w_direct - w_herm).max()),
                              "Bu(1,0,0,1)": Bu1.tolist()}

    # ---- (b) force amplitudes against the submitted mapping gradient and PBME vector field
    class LVC2D(TwoStateModel):
        nbath = 2
        name = "g09k_lvc2d_toy"

        def h(self, R):
            R = np.asarray(R, float)
            out = np.zeros(R.shape[:-1] + (2, 2))
            out[..., 0, 0] = KAP * R[..., 0]
            out[..., 1, 1] = -KAP * R[..., 0]
            out[..., 0, 1] = out[..., 1, 0] = LAM * R[..., 1]
            return out

        def dh_dR(self, R):
            R = np.asarray(R, float)
            out = np.zeros(R.shape[:-1] + (2, 2, 2))
            out[..., 0, 0, 0] = KAP
            out[..., 0, 1, 1] = -KAP
            out[..., 1, 0, 1] = out[..., 1, 1, 0] = LAM
            return out

        def bath_potential(self, R):
            return np.zeros(np.asarray(R, float).shape[:-1])

        def dbath_dR(self, R):
            return np.zeros(np.asarray(R, float).shape)

    model = LVC2D()
    z = rng.normal(size=(10000, 4))
    x = z * np.sqrt(0.5)                                   # hbar = 1: x = z sqrt(hbar/2)
    R0 = np.zeros(2)
    g_sub = np.array([grad_mapping_hamiltonian_R(xi, R0, model, 1.0, TraceConvention.TRACELESS) for xi in x[:2000]])
    a_mine = a_of_z(z[:2000])
    st = np.concatenate([x[0], R0, np.array([0.3, -0.7])])
    vf = pbme_vector_field(st, model, hbar=1.0, mass=1.0, convention=TraceConvention.TRACELESS)
    res["b_force"] = {"grad_HmR_minus_a": float(np.abs(g_sub - a_mine).max()),
                      "Pdot_plus_a": float(np.abs(vf[6:8] + a_of_z(z[0])).max()),
                      "xdot_at_R0": float(np.abs(vf[:4]).max()), "n_points": 2000}

    # ---- (c) multiplication matrices
    Agh6 = mult_matrices_gh(m6)
    Alad6 = mult_matrices_ladder(m6)
    T4 = hermite_T_matrices(m4)
    Dm = D_mats()
    dh = np.array([[[KAP, 0.0], [0.0, -KAP]], [[0.0, LAM], [LAM, 0.0]]])
    GH4 = np.array([force_matrix(np.array([0.0]), real_hamiltonian(dh[j][None]), T4, m4)[0].real for j in range(2)])
    Dreal = np.array([real_hamiltonian(dh[j][None])[0].real for j in range(2)])
    idx4 = {n: i for i, n in enumerate(m4)}
    U4 = np.zeros((2, len(m4), len(m4)))
    for jn, n in enumerate(m4):
        for aa in range(4):
            for bb in range(4):
                m = list(n)
                m[aa] += 1
                m[bb] += 1
                i = idx4.get(tuple(m))
                if i is not None:
                    U4[:, i, jn] += 0.25 * Dreal[:, aa, bb]
    sel4 = [m6.index(n) for n in m4]
    Agh4 = Agh6[:, sel4][:, :, sel4]
    res["c_matrices"] = {"gh_vs_ladder_order6": float(np.abs(Agh6 - Alad6).max()),
                         "real_form_vs_D": float(np.abs(Dreal - Dm).max()),
                         "A_vs_submitted_G_plus_U_order4": float(np.abs(Agh4 - (GH4 + U4)).max()),
                         "max_abs_A": float(np.abs(Agh6).max())}

    # ---- (d) leakage structure
    P2 = [m6.index(n) for n in m2]
    Q4 = [m6.index(n) for n in m6 if sum(n) == 4]
    Q6 = [m6.index(n) for n in m6 if sum(n) == 6]
    PAQ6 = Agh6[:, P2][:, :, Q6]
    PAQ4 = Agh6[:, P2][:, :, Q4]
    PGQ4 = GH4[:, :11][:, :, 11:]
    res["d_leakage"] = {"max|PAQ6|": float(np.abs(PAQ6).max()), "max|PAQ4 - PG_HQ4|": float(np.abs(PAQ4 - PGQ4).max()),
                        "max|PAQ4|": float(np.abs(PAQ4).max()),
                        "rank_PAQ4_stack": int(np.linalg.matrix_rank(np.concatenate([PAQ4[0], PAQ4[1]], 0), tol=1e-12))}

    # ---- (e) in-sector difference
    RH, GH2 = sec.hermite(np.zeros(3), [F_mat()[:, 0], F_mat()[:, 1]], [0.0, 0.0], [0.0, 0.0], tr=0.0,
                          convention="traceless")
    App = Agh6[:, P2][:, :, P2]
    Dif = GH2 - App                                         # = L_P - PAP per unit i k_j
    off_vac = float(np.abs(Dif[:, :, 1:]).max())
    col = Dif[:, :, 0]
    in_range = float(np.abs(col - (sec.Bu @ (sec.DuW @ col.T)).T).max())
    readout = {}
    for kk in ([1.0, 0.0], [0.0, 1.0], [0.7, -1.3]):
        kk = np.array(kk)
        f0 = sec.Bu @ np.array([1.0, 0.0, 0.0, 1.0])       # Tr rho_W = 1 (Fourier amplitude 1)
        v = 1j * np.einsum("j,jmn->mn", kk, App - GH2) @ f0   # (PAP - L_P) f0 for d_P -> i k
        expected = np.concatenate([[0.0], 0.5 * 1j * (F_mat() @ kk)])
        readout[str(kk.tolist())] = {"D_W": float(np.abs(sec.DuW @ v - expected).max()),
                                     "D_G": float(np.abs(sec.DuG @ v - expected).max())}
    res["e_in_sector"] = {"max_off_vacuum_column": off_vac, "vacuum_column_outside_RanBu": in_range,
                          "vacuum_column": col.tolist(), "readout_vs_quarter_dh_dP_tr": readout,
                          "max_abs_RH": float(np.abs(RH).max())}

    # ---- (f) block invariance
    inv = 0.0
    for _ in range(50):
        kk = rng.normal(size=2) * 2
        Lp = 1j * np.einsum("j,jmn->mn", kk, GH2)
        for Pi in (sec.PG_vac, sec.PG_phys, sec.PG_coh):
            inv = max(inv, float(np.abs(Pi @ Lp - Lp @ Pi).max()))
    res["f_block_invariance"] = inv

    ok = (res["ordering_matches_submitted"] and res["a_physical_init"]["Bu(1,0,0,1)_minus_w_coeffs"] <= 1e-15
          and res["a_physical_init"]["w_expansion_check"] <= 1e-12
          and res["b_force"]["grad_HmR_minus_a"] <= 1e-14 and res["b_force"]["Pdot_plus_a"] <= 1e-14
          and res["b_force"]["xdot_at_R0"] == 0.0
          and res["c_matrices"]["gh_vs_ladder_order6"] <= 1e-13 and res["c_matrices"]["A_vs_submitted_G_plus_U_order4"] <= 1e-13
          and res["d_leakage"]["max|PAQ6|"] <= 1e-14 and res["d_leakage"]["max|PAQ4 - PG_HQ4|"] <= 1e-14
          and off_vac <= 1e-14 and in_range <= 1e-14
          and all(v["D_W"] <= 1e-14 and v["D_G"] <= 1e-14 for v in readout.values()) and inv <= 1e-14)
    res["PASS"] = bool(ok)
    (run / "g09k_K1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("e_in_sector",)}, indent=1))
    print("e:", {k: v for k, v in res["e_in_sector"].items() if k != "vacuum_column"})


if __name__ == "__main__":
    main()
