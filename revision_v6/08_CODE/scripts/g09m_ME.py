#!/usr/bin/env python3
"""G09-M stage M-E: physical-utility controls (runbook S20261115-01, Amendment 1).

E1 (falsifier ii): with the SUBMITTED original-basis generator on V_<=4 (70 modes, bath point P2: traceful,
rotating, non-commuting, complex h), the physical readout u = 2 B_2^T (T c)_{K=2} of the exact frozen-R Fourier
evolution is unchanged when non-physical content (grades 0, 1, 3, 4 and the charge != 0 part of grade 2) is added.
E3 (corollary data): dimensions of the (grade, charge) blocks.

Usage: g09m_ME.py RUN_DIR --src SOURCE_ROOT
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from hgcp.g09g_sector import Sector  # noqa: E402
from hgcp.g09m_ghcap import (A_SCAL, J4, all_modes, gamma, grade_modes, grade_slices, scale_closed,  # noqa: E402
                             T_matrix)

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)


def herm(t, b):
    return t * np.eye(2) + b[0] * SX + b[1] * SY + b[2] * SZ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    t0 = time.time()
    sec = Sector(a.src)
    from mqcle.hermite.operator import active_modes, force_matrix, hermite_T_matrices, real_hamiltonian, rotation_matrix
    modes = [tuple(m) for m in active_modes(2, 4, None)]
    Tm = hermite_T_matrices(modes)
    h = herm(0.25, (0.3, 0.2, -0.2))
    dh = [herm(0.2, (0.0, 0.0, 1.0)), herm(-0.35, (0.5, 0.15, 0.0))]
    R = np.real(rotation_matrix(real_hamiltonian(h[None]), 1.0, modes)[0])
    G = [np.real(force_matrix(np.array([aj]), real_hamiltonian(d[None]), Tm, modes)[0]) for d, aj in zip(dh, A_SCAL)]
    T = T_matrix(modes, all_modes(4), scale_closed(4))
    Ti = np.linalg.inv(T)
    sl = grade_slices(4)
    T2 = T_matrix(sec.modes, list(grade_modes(0)) + list(grade_modes(2)), scale_closed(2))
    B2 = (T2 @ sec.Bu)[1:]
    rng = np.random.default_rng(20261115)
    u0 = np.array([1.0, 0.0, 0.0, 1.0])
    q_phys = np.zeros(70)
    q_phys[sl[2]] = B2 @ u0
    q_mix = rng.normal(size=70)
    q_mix[sl[2]] -= B2 @ (2 * B2.T @ q_mix[sl[2]])          # remove the physical part of grade 2
    q_mix *= np.linalg.norm(q_phys) / np.linalg.norm(q_mix)
    c_phys, c_mix = Ti @ q_phys, Ti @ q_mix
    ks = rng.uniform(-3, 3, (200, 2))
    dev, devG, scale = 0.0, 0.0, 0.0
    for k in ks:
        U = expm(1.0 * (R + 1j * (k[0] * G[0] + k[1] * G[1])))
        up = 2 * B2.T @ (T @ (U @ c_phys))[sl[2]]
        um = 2 * B2.T @ (T @ (U @ (c_phys + c_mix)))[sl[2]]
        dev = max(dev, float(np.abs(um - up).max()))
        scale = max(scale, float(np.abs(up).max()))
        Ug = T @ U @ Ti                                     # regraded propagator: grade/charge leakage
        devG = max(devG, float(np.abs(Ug[sl[2], :][:, [i for i in range(70) if not sl[2].start <= i < sl[2].stop]]).max()))
    dims = {}
    for K in range(5):
        evJ = np.round(np.linalg.eigvals(gamma(J4, K)).imag).astype(int)
        dims[f"K{K}"] = {str(q): int(np.sum(evJ == q)) for q in sorted(set(evJ.tolist()))}
    out = {"E1_physical_readout_dev_abs": dev, "E1_physical_scale": scale, "E1_rel": dev / scale,
           "E1_grade2_row_leakage_max": devG, "E1_pass": dev / scale <= 1e-15,
           "E3_charge_sector_dims": dims, "n_k": len(ks), "T": 1.0,
           "q_mix_norm": float(np.linalg.norm(q_mix)), "q_phys_norm": float(np.linalg.norm(q_phys)),
           "seconds": round(time.time() - t0, 2), "python": platform.python_version(), "numpy": np.__version__}
    Path(a.run_dir, "g09m_ME.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("E1_rel", "E1_grade2_row_leakage_max", "E1_pass", "seconds")}))


if __name__ == "__main__":
    main()
