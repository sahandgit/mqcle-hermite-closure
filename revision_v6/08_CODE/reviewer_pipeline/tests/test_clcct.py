"""Self-tests of G13-2D-CI Amendment A6 (stage 1 of clcct_cli).  Environment: CLCCT_G13_UNITS, CLCCT_G13_CONFIG (set by stage 1)."""
import json, os, shutil, tempfile
from pathlib import Path
import numpy as np
import yaml
from reviewer_pipeline import clcct
from reviewer_pipeline.g13ci_model import params_from

ROOT = Path(__file__).resolve().parents[3]


def _cfg(): return yaml.safe_load(Path(os.environ.get("CLCCT_G13_CONFIG", ROOT / "configs" / "g13ci_v1.yaml")).read_text())


def test_nodes_integrate_the_gaussian():
    """Weights include phi: sum = Phi(7) - Phi(-7) and the second moment, for 0 to 6 crossings, strictly increasing nodes."""
    L = clcct.Line(params_from(_cfg()["model"])); out = {}
    for pcs in ([], [13.2], [11.48, 11.507, 13.2177, 14.73, 20.0], [-11.97, 11.48, 11.507, 13.2177, 14.73, 20.0]):
        P, W, iv = L.nodes(pcs, 60, 2.0); m2 = W @ P ** 2 - (L.p.Px0 ** 2 + L.p.sig_Px ** 2)
        assert np.all(np.diff(P) > 0) and abs(W.sum() - (1 - 2.56e-12)) < 1e-7 and abs(m2) < 1e-4, (pcs, W.sum(), m2)
        assert all(a < c < b for c, (a, b) in zip(sorted(pcs), iv)); out[len(pcs)] = [int(P.size), float(W.sum())]
    return out


def test_seed_keys_distinct_from_g13():
    from reviewer_pipeline.g13ci import KIND_ID
    assert 7 not in KIND_ID.values() and 8 not in KIND_ID.values()
    a = clcct.seed(20261122, 7, 0)[1]; b = clcct.seed(20261122, 8, 0)[1]; c = clcct.seed(20261122, 7, 1)[1]
    assert len({a, b, c}) == 3; return {"seeds": [a, b, c]}


def test_line_evaluate_equals_direct_sum():
    """F and F0 are the phi-weighted sums of the frozen PF-CCT outputs / norm (direct call on the same nodes)."""
    from reviewer_pipeline import pf
    from reviewer_pipeline.g13ci_drivers import q_observables
    L = clcct.Line(params_from(_cfg()["model"])); Y = (-0.55, 0.3, -2.5, 5.26); P = np.array([12.0, 13.21, 13.22, 20.0, 25.0]); W = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    T = [22.0, 44.0]; F, F0, mx = L.evaluate(Y, P, W, T, chunk=2)
    out = pf.run_batch_pf(L.m, L.states(Y, P), T, 1.0, obs=q_observables())
    for j, t in enumerate(T):
        assert np.allclose(F[j], (out[t][1] / L.nc) @ W, rtol=0, atol=1e-14) and np.allclose(F0[j], (out[t][0] / L.nc) @ W, rtol=0, atol=1e-14)
    return {"max_abs_dO": mx}


def test_states_are_the_pf_ring():
    """Line states equal g13ci_drivers.ring2 on the same (x, y, Px, Py, theta): s0 = n1* + 1/4 and |S| on the PF ring."""
    from reviewer_pipeline.g13ci_drivers import ring2, N1S
    L = clcct.Line(params_from(_cfg()["model"])); Y = (-0.6, 0.1, 1.0, 0.7); P = np.array([15.0, 21.0])
    z = L.states(Y, P); ref = ring2(N1S, np.array([[-0.6, -0.6], [0.1, 0.1]]), np.array([[15.0, 21.0], [1.0, 1.0]]), np.array([0.7, 0.7]))
    assert np.array_equal(z, ref); return {"s0": float(z[0, 0])}


def test_locator_finds_the_pilot_crossings():
    """Pilot lines (A6.2 locator, T_A6): d854 phase 0 finds the crossing near 13.20 (pilot 13.204-13.218); L000 near 14.56."""
    L = clcct.Line(params_from(_cfg()["model"])); out = {}
    for tag, Y, ref in (("d854", (-0.5427432483019484, 0.30032527384790736, -2.4996508343907005, 5.264511471227022), 13.21),
                        ("L000", (-0.5867860084671281, 0.3206776747378829, -4.6383445790554205, 2.4355807733650416), 14.56)):
        pcs, thr = L.locate(Y); assert min(abs(c - ref) for c in pcs) < 0.03, (tag, pcs); out[tag] = [round(c, 4) for c in pcs]
    return out


def test_crossfit_cv_unbiased_and_calibrated():
    """Synthetic draws with a correlated control: the cross-fitted estimate is unbiased and its SE calibrated (fixed seed, 2000 replicas)."""
    rng = np.random.default_rng(3); z = []; mu, mu0 = 0.03, 0.5
    for _ in range(2000):
        G0 = mu0 + 0.2 * rng.standard_normal(48); G = mu - 0.15 * (G0 - mu0) + 0.02 * rng.standard_normal(48)
        m, s, b = clcct.crossfit_cv(G, G0, mu0, 0.0, np.arange(48) % 2); z.append((m - mu) / s)
    z = np.array(z); assert abs(z.mean()) < 0.08 and 0.9 < z.std() < 1.15, (z.mean(), z.std())
    pm, ps = clcct.plain(np.arange(5.0)); assert pm == 2.0 and abs(ps - np.sqrt(2.5 / 5)) < 1e-12
    return {"z_mean": float(z.mean()), "z_sd": float(z.std())}


def test_line_checkpoints_are_reused():
    d = Path(tempfile.mkdtemp())
    try:
        class Fake:
            calls = 0
        def fake_line(L, Y, nv, rho, T):
            Fake.calls += 1; return {"Y": list(Y), "pcs": [], "n_nodes": 1, "added": 0, "flagged_after_loop": 0, "weight_sum": 1.0, "F": [[0.0] * 3], "F0": [[0.0] * 3], "max_abs_dO": 0.0, "s": 0.0, "nv": nv, "rho": rho, "n_scan": 1}
        orig = clcct.line_with_outlier_rule; clcct.line_with_outlier_rule = fake_line
        try:
            clcct.unit_lines(None, [(0, 0, 0, 0), (1, 1, 1, 1)], [0, 1], 60, 2.0, d, "k1", [1.0], log=lambda m: None); n1 = Fake.calls
            clcct.unit_lines(None, [(0, 0, 0, 0), (1, 1, 1, 1)], [0, 1], 60, 2.0, d, "k1", [1.0], log=lambda m: None); n2 = Fake.calls
            clcct.unit_lines(None, [(0, 0, 0, 0), (1, 1, 1, 1)], [0, 1], 60, 2.0, d, "k2", [1.0], log=lambda m: None); n3 = Fake.calls
        finally: clcct.line_with_outlier_rule = orig
        assert (n1, n2, n3) == (4, 4, 8), (n1, n2, n3)
    finally: shutil.rmtree(d, ignore_errors=True)
    return {"calls": [n1, n2, n3]}


ALL = [test_nodes_integrate_the_gaussian, test_seed_keys_distinct_from_g13, test_states_are_the_pf_ring, test_crossfit_cv_unbiased_and_calibrated,
       test_line_checkpoints_are_reused, test_line_evaluate_equals_direct_sum, test_locator_finds_the_pilot_crossings]
