#!/usr/bin/env python3
"""G09-F Task A (repaired): two-level bound with certified Chebyshev actions; dense expm only on tiny meshes."""
import json, pathlib, sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.dg import DGSpace, ForceOperator, pauli_force_matrices, prolongation  # noqa: E402
from hgcp.g06_checks import mesh_cases  # noqa: E402
from hgcp.chebyshev import choose_degree, cheb_expm_skew  # noqa: E402
rng = np.random.default_rng(7); out = []; ok = True
def act(op, v, tau):
    Lam = op.certified_lambda(); z = tau * Lam; m, tail = choose_degree(z, 1e-13)
    return cheb_expm_skew(lambda V: op.apply(V) / Lam, v, z, m), tail, Lam
for mname in ("uniform_p2", "h_2to1", "p_nonconforming"):
    s = DGSpace(mesh_cases()[mname])
    for kind, plus in (("h", s.mesh.refine(lambda lf, b: True)), ("p", s.mesh.with_degrees(lambda lf, b: lf.p + 2))):
        sp_ = DGSpace(plus); P = prolongation(s, sp_)
        for fname, F in (("ci_aniso", np.array([[0, .3], [0, 0], [1.5, 0]])), ("ci_iso", np.array([[0, 1.], [0, 0], [1., 0]])), ("generic", rng.normal(size=(3, 2)))):
            G = pauli_force_matrices(F, [1.5, -1.0])
            op, opp = ForceOperator.on_space(s, s.assemble(), G), ForceOperator.on_space(sp_, sp_.assemble(), G)
            J = lambda U: (P @ U.T).T
            dense = 4 * sp_.ndof <= 1200
            if dense:
                L, Lp = op.matrix().toarray(), opp.matrix().toarray(); Jm = np.kron(np.eye(4), P.toarray())
                DL = np.linalg.norm((Lp @ Jm - Jm @ L) @ L, 2)
            Lam, Lamp = op.certified_lambda(), opp.certified_lambda()
            DL_mf = (Lamp + Lam) * Lam                                   # matrix-free conservative bound
            for vname in ("random", "smooth"):
                U = rng.normal(size=(4, s.ndof)) if vname == "random" else np.stack(
                    [s.project(lambda X, Y: np.exp(-(X * X + Y * Y) / .3) * c) for c in (1, .4, -.3, .2)])
                nu = np.linalg.norm(U); Du = np.linalg.norm(opp.apply(J(U)) - J(op.apply(U)))
                for tau in (1e-4, 1e-3, 0.01, 0.05):
                    wp, tp, _ = act(opp, J(U), tau); wc, tc, _ = act(op, U, tau)
                    Et = np.linalg.norm(wp - J(wc))
                    Bmf = tau * Du + 0.5 * tau ** 2 * DL_mf * nu
                    B = tau * Du + 0.5 * tau ** 2 * (DL if dense else DL_mf) * nu
                    good = Et <= B + (tp + tc) * nu * (1 + 1e-9) + 1e-14
                    rec = {"mesh": mname, "enrich": kind, "force": fname, "state": vname, "tau": tau, "ndof_plus": 4 * sp_.ndof,
                           "E_cheb": Et, "B": B, "B_matrixfree": Bmf, "cheb_allow": (tp + tc) * nu, "ratio_E_over_tauDu": Et / (tau * Du), "pass": bool(good)}
                    if dense and tau <= 0.01:
                        rec["E_dense"] = float(np.linalg.norm((expm(tau * Lp) @ Jm - Jm @ expm(tau * L)) @ U.ravel()))
                    ok &= good; out.append(rec)
pathlib.Path(sys.argv[1], "g09f_defect_v2.json").write_text(json.dumps({"cases": out, "pass": bool(ok)}, indent=1, default=float))
sm = [c["ratio_E_over_tauDu"] for c in out if c["tau"] == 1e-4]
dd = [abs(c["E_dense"] - c["E_cheb"]) for c in out if "E_dense" in c]
print("pass", ok, len(out), "E/(tau|Du|) at tau=1e-4: %.4f-%.4f" % (min(sm), max(sm)), "dense-vs-cheb max %.1e" % max(dd),
      "B_mf/B median %.1f" % np.median([c["B_matrixfree"] / c["B"] for c in out]), "max ndof+", max(c["ndof_plus"] for c in out))
