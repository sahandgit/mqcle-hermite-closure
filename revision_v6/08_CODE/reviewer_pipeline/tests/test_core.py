"""Stage-1 self-tests: (1) f, Df, D2f, D3f vs sympy for Tully, NL vibronic and the 2-D CI model; (2) adjoint CCT vs the
G09-P forward-jet implementation (identical GL node quadrature); (3) zero-time normalisation; (4) traceless trace correction."""
import json, sys, time
from pathlib import Path
import numpy as np, sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reviewer_pipeline.models import Tully, Vibronic, AnharmonicCI
from reviewer_pipeline.trajectories import rhs, derivatives
from reviewer_pipeline.mapping import sample, Observable, tully_observables
from reviewer_pipeline.cct import run_batch
def sym_check(model, bfun, Vfun, d, rng):
    xs = sp.symbols(f"x0:{4 + 2 * d}", real=True); s0, S, R, P = xs[0], sp.Matrix(xs[1:4]), xs[4:4 + d], xs[4 + d:]
    b = sp.Matrix(bfun(R)); V = Vfun(R); f = [sp.Integer(0)] + list(2 * b.cross(S)) + [P[j] / float(model.M[j]) for j in range(d)]
    f += [-sp.diff(V, R[j]) - sum(sp.diff(b[a], R[j]) * S[a] for a in range(3)) for j in range(d)]
    n = len(xs); x = rng.normal(size=(n, 3)); x[0] = np.abs(x[0]) + 1; Df, D2, D3 = derivatives(model, x); err = 0.0
    F = sp.lambdify(xs, f, "numpy"); err = max(err, float(np.abs(np.array([np.broadcast_to(np.asarray(v, float), x.shape[1:]) for v in F(*x)]) - rhs(model, x)).max()))
    for m in range(n):
        g1 = [sp.diff(f[m], xs[i]) for i in range(n)]
        for i in range(n):
            if g1[i] != 0: err = max(err, float(np.abs(sp.lambdify(xs, g1[i], "numpy")(*x) - Df[m, i]).max()))
            g2 = [sp.diff(g1[i], xs[j]) for j in range(n)]
            for j in range(n):
                if g2[j] != 0: err = max(err, float(np.abs(sp.lambdify(xs, g2[j], "numpy")(*x) - D2[m, i, j]).max()))
                for k in range(n):
                    g3 = sp.diff(g2[j], xs[k])
                    if g3 != 0: err = max(err, float(np.abs(sp.lambdify(xs, g3, "numpy")(*x) - D3[m, i, j, k]).max()))
        # zero entries: every symbolic zero must be numerically zero
    nz = [(m, i, j, k) for m in range(n) for i in range(n) for j in range(n) for k in range(n) if sp.diff(f[m], xs[i], xs[j], xs[k]) == 0 and np.abs(D3[m, i, j, k]).max() > 0]
    return err, len(nz)
def run(rd):
    rd = Path(rd); rng = np.random.default_rng(1); out = {}; t0 = time.time()
    A, B, C, D, E0 = 0.10, 0.28, 0.015, 0.06, 0.05
    out["sym_tully"] = sym_check(Tully(), lambda R: [C * sp.exp(-D * R[0] ** 2), 0, (A * sp.exp(-B * R[0] ** 2) - E0) / 2], lambda R: (E0 - A * sp.exp(-B * R[0] ** 2)) / 2, 1, rng)
    out["sym_nl"] = sym_check(Vibronic("NL"), lambda R: [0.4, 0, 0.6 * R[0] + 0.2 + 0.05 * R[0] ** 2], lambda R: R[0] ** 2 / 2 + 0.01 * R[0] ** 4, 1, rng)
    ci = AnharmonicCI(kappa=0.05, lam=0.03, eta=0.002, M=1.0, w=0.3)
    out["sym_ci"] = sym_check(ci, lambda R: [0.03 * R[1], 0, 0.05 * R[0]], lambda R: 0.3 ** 2 * (R[0] ** 2 + R[1] ** 2) / 2 + 0.002 * (R[0] ** 4 + R[1] ** 4), 2, rng)
    # adjoint vs G09-P forward jets
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hgcp.g09p_cct import GModel, run_cct_general
    from hgcp.g09o_cct import OBS, mc_nodes
    want = [(ps, Bs) for ps, Bs in OBS if ps in ("Sz", "Sx", "Sy", "psi0") and Bs in ("1", "cosP", "sinP")]
    cmap = {"Sz": (0, [0, 0, 0, 1]), "Sx": (0, [0, 1, 0, 0]), "Sy": (0, [0, 0, 1, 0]), "psi0": (-1, [1, 0, 0, 0])}
    mine = [Observable(f"{p}*{b}", *cmap[p], b) for p, b in want]; adj = {}
    for kind in ("A", "B", "NL"):
        y0, _ = mc_nodes(40, np.random.default_rng(5)); res, info = run_cct_general(GModel(kind), y0, [0.4, 0.8], 0.0025, hmax=0.4, ngl=8, obs=want)
        r2 = run_batch(Vibronic(kind), mine, y0, [0.4, 0.8], 0.0025, nodes=(info["nodes"], info["weights"]))
        adj[kind] = max(float(np.abs(r2[t][1] - res[t]["dO"]).max() / np.abs(res[t]["dO"]).max()) for t in (0.4, 0.8))
        adj[kind + "_value"] = max(float(np.abs(r2[t][0] - res[t]["O"]).max()) for t in (0.4, 0.8))
    out["adjoint_vs_forward_rel"] = adj
    # zero-time normalisation and traceless trace correction (Tully, P0 = 30)
    x0, w = sample(200000, np.random.default_rng(7), "signopt", -15.0, 30.0, 10 / 30, 1.5); obs = tully_observables()
    v = [(w * o.value(x0, 1)).mean() for o in obs]; se = [(w * o.value(x0, 1)).std() / np.sqrt(len(w)) for o in obs]
    out["t0_norm_z"] = [float((a - e) / s) if s > 0 else float(a - e) for a, e, s in zip(v, [1, 0, 0, 0, 1], se)]
    t1 = time.time(); r = run_batch(Tully(), obs, x0[:, :40], [900.0, 1000.0], 1.0); out["tully_40traj_2times_s"] = round(time.time() - t1, 1)
    out["tully_trace_correction_max"] = float(max(np.abs(r[t][1][4]).max() for t in r))
    out["tully_corr_rms_p2"] = {str(t): float(np.sqrt((r[t][1][1] ** 2).mean())) for t in r}
    out["seconds"] = round(time.time() - t0, 1)
    out["PASS"] = bool(max(out["sym_tully"][0], out["sym_nl"][0], out["sym_ci"][0]) < 1e-10 and max(out["sym_tully"][1], out["sym_nl"][1], out["sym_ci"][1]) == 0
                       and max(v for k, v in adj.items() if not k.endswith("_value")) < 1e-8 and max(abs(z) for z in out["t0_norm_z"]) < 4
                       and out["tully_trace_correction_max"] < 1e-12)
    (rd / "test_core.json").write_text(json.dumps(out, indent=1) + "\n"); return out
if __name__ == "__main__": print(json.dumps(run(sys.argv[1])))
