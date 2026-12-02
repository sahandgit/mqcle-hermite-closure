#!/usr/bin/env python3
"""G09-F step 1: hierarchical Hermite-force defect D = L+ J - J L, Galerkin identity, two-level bound (dense, tiny meshes)."""
import json, pathlib, sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.dg import DGSpace, ForceOperator, pauli_force_matrices, prolongation  # noqa: E402
from hgcp.g06_checks import mesh_cases  # noqa: E402
out, ok = [], True
rng = np.random.default_rng(7)
for mname in ("hp_mixed", "periodic_hp", "h_4to1"):
    s = DGSpace(mesh_cases()[mname])
    for kind, plus in (("h", s.mesh.refine(lambda lf, b: True)), ("p", s.mesh.with_degrees(lambda lf, b: lf.p + 2))):
        sp_ = DGSpace(plus)
        for fname, F in (("ci", np.array([[0, .8], [0, 0], [1., 0]])), ("rotated_generic", rng.normal(size=(3, 2)))):
            G = pauli_force_matrices(F, [1.5, -1.0])
            L = ForceOperator.on_space(s, s.assemble(), G).matrix().toarray()
            Lp = ForceOperator.on_space(sp_, sp_.assemble(), G).matrix().toarray()
            P = prolongation(s, sp_).toarray(); J = np.kron(np.eye(4), P)
            gal = np.abs(J.T @ Lp @ J - L).max() / np.abs(L).max()
            D = Lp @ J - J @ L; DLop = np.linalg.norm(D @ L, 2)
            for tau in (0.01, 0.05):
                E = expm(tau * Lp) @ J - J @ expm(tau * L)
                for vname, u in (("random", rng.normal(size=L.shape[0])),
                                 ("smooth", np.concatenate([s.project(lambda X, Y: np.exp(-(X * X + Y * Y) / .3) * c) for c in (1, .4, -.3, .2)]))):
                    act = np.linalg.norm(E @ u); eta = tau * np.linalg.norm(D @ u)
                    bnd = eta + 0.5 * tau ** 2 * DLop * np.linalg.norm(u)
                    good = gal < 1e-13 and act <= bnd * (1 + 1e-9) + 1e-14
                    ok &= good
                    out.append({"mesh": mname, "enrich": kind, "force": fname, "tau": tau, "state": vname, "galerkin": gal,
                                "actual": act, "eta_H": eta, "bound": bnd, "eff_eta": act / max(eta, 1e-300), "pass": bool(good)})
pathlib.Path(sys.argv[1], "g09f_defect.json").write_text(json.dumps({"cases": out, "pass": bool(ok)}, indent=1, default=float))
r = np.array([[c["actual"] / c["bound"], c["eff_eta"]] for c in out])
print("pass", ok, len(out), "galerkin max %.1e" % max(c["galerkin"] for c in out), "actual/bound %.2f-%.2f" % (r[:, 0].min(), r[:, 0].max()), "actual/eta_H %.2f-%.2f" % (r[:, 1].min(), r[:, 1].max()))
