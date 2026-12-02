"""G12-D self-tests (stage 1; inexpensive): streams, checkpoints, reconstruction, reference coverage, uncertainty
functional, unit replay, forward-jet vs adjoint (G12-A smoke criteria N3)."""
import json, math, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
def run(rd, raw):
    from reviewer_pipeline import seeds, production, c6, runner
    from reviewer_pipeline.util import save_unit, load_unit
    from reviewer_pipeline.tully import OBS, NAMES
    out, t0 = {}, time.time()
    reg = production.registry(production.REGISTERED) + c6.registry({"master_seed": 20261116, "n_batches": 40, "batch": 120, "n_ref": 40})
    chk = seeds.check_registry(reg); a, b, c = (seeds.generator(k).random(8) for k in ((1, 2, 0, 5, 0), (1, 2, 0, 5, 0), (1, 2, 0, 5, 1)))
    out["streams"] = {"units": chk["n_units"], "duplicates": len(chk["duplicates"]), "replay_identical": bool(np.array_equal(a, b)), "distinct_key_differs": bool(not np.allclose(a, c)),
                      "pass": chk["n_units"] == 647 and not chk["duplicates"] and np.array_equal(a, b) and not np.allclose(a, c)}
    td = Path(tempfile.mkdtemp(prefix="g12d_selftest_")); u = {"uid": "X", "kind": "main"}
    save_unit(td, "X", {"a": np.arange(5.0)}, {"uid": "X"}); ok1 = load_unit(td, "X") is not None
    z = (td / "X.npz").read_bytes(); (td / "X.npz").write_bytes(z[:-1] + bytes([z[-1] ^ 1])); ok2 = load_unit(td, "X") is None
    todo = runner.pending([u], td, lambda m: None); ok3 = len(todo) == 1 and not (td / "X.json").exists() and len(list((td / "_quarantine").iterdir())) == 2
    out["checkpoints"] = {"roundtrip": ok1, "corruption_detected": ok2, "quarantined_not_deleted": ok3, "pass": ok1 and ok2 and ok3}
    g = np.random.default_rng(5); x = np.vstack([g.uniform(0, 3, 50), g.normal(size=(3, 50)), g.normal(size=(2, 50))]); vals = {o.name: o.value(x, 1) for o in OBS}
    p1 = -0.5 + 0.5 * x[0] + 0.5 * x[3]; rho12 = vals["re_c12"] + 1j * vals["im_c12"]; rho = np.array([[p1, rho12], [np.conj(rho12), vals["p2"]]])
    out["reconstruction"] = {"p1+p2-trace": float(np.max(np.abs(p1 + vals["p2"] - vals["trace"]))), "re-S1/2": float(np.max(np.abs(vals["re_c12"] - x[1] / 2))),
                             "im+S2/2": float(np.max(np.abs(vals["im_c12"] + x[2] / 2))), "hermitian": float(np.max(np.abs(rho - np.conj(np.transpose(rho, (1, 0, 2))))))}
    out["reconstruction"]["pass"] = max(v for v in out["reconstruction"].values()) <= 1e-14
    refs = production.References(raw); cov = {}
    for P0 in seeds.P0_LIST:
        T = production.times_for(P0); D = refs._l(P0); r = []
        for t in T:
            for o in production.OBS3:
                refs.qcle(P0, o, t); refs.pbme(P0, o, t); uq, how = refs.u_Q(P0, o, t); r.append((uq, how))
        cov[P0] = {"final_frame": float(D["qt"][-1]), "registered_T": T[-1], "max_uQ": max(v[0] for v in r), "amendment_A1_points": sum("A1" in h for _, h in r)}
    out["references"] = {"coverage": cov, "pass": all(v["final_frame"] == v["registered_T"] and v["max_uQ"] < 2e-3 for v in cov.values())
                         and all(cov[P0]["amendment_A1_points"] == (9 if P0 == 70 else 0) for P0 in cov)}
    G = np.random.default_rng(11); M = 4000; n = 400; mu = np.array([0.2, 0.1]); C = np.array([[1.0, 0.6], [0.6, 0.8]]); Lc = np.linalg.cholesky(C)
    draw = lambda m: (mu[:, None] + Lc @ G.standard_normal((2, m)))
    xs = draw(n); base = {("a", 0): {"x": xs[0], "E": 0.0, "s": 0.0, "uQ": 0.0, "dt": 0.0}, ("a", 1): {"x": xs[1], "E": 0.0, "s": 0.0, "uQ": 0.0, "dt": 0.0}}
    an = c6.linfunc(base, {("a", 1): 1.0, ("a", 0): -1.0})["sd_dO"]; mc = float(np.std([np.diff(draw(n).mean(1))[0] for _ in range(M)], ddof=1))
    out["linear_functional"] = {"analytic_sd": an, "monte_carlo_sd": mc, "pass": abs(an / mc - 1) < 0.15}
    uu = dict(production.registry({**production.REGISTERED, "P0": [100], "n_batches": 1, "batch": 2})[0], times=[60.0, 120.0], uid="replay"); d1, d2 = td / "r1", td / "r2"
    production.run_unit(uu, d1); production.run_unit(uu, d2); A1, A2 = load_unit(d1, uu["uid"])[1], load_unit(d2, uu["uid"])[1]
    out["unit_replay"] = {"bitwise_identical": all(np.array_equal(A1[k], A2[k]) for k in A1), "finite": bool(np.isfinite(A1["dO"]).all()), "pass": all(np.array_equal(A1[k], A2[k]) for k in A1)}
    from reviewer_pipeline import g12a_smoke
    cs = g12a_smoke.compute(); R = json.loads(g12a_smoke.REF.read_text()); dev = max(float(np.max(np.abs(np.array(cs[k]) - np.array(R[k])))) for k in ("w", "O", "dO", "fj_dO", "adjGL_dO"))
    fa = float(np.max(np.abs(np.array(cs["fj_dO"]) - np.array(cs["adjGL_dO"]))))
    out["N3_forward_jets_vs_adjoint"] = {"max_dev_vs_reference": dev, "fj_minus_adjoint": fa, "c1_max": max(cs["c1"].values()), "pass": dev <= 1e-9 and fa <= 1e-6 and max(cs["c1"].values()) <= 1e-12}
    shutil.rmtree(td, ignore_errors=True)
    from reviewer_pipeline.resources import current_mem_mb
    from reviewer_pipeline.util import peak_rss_mb
    from reviewer_pipeline.models import Tully
    from reviewer_pipeline.mapping import sample
    from reviewer_pipeline.cct import run_batch
    mt = Tully(); xs, _ = sample(2, seeds.generator((9, 0, 0, 0, 7)), "signopt", -15.0, 30, 10 / 30, 1.5)
    for _ in range(2): run_batch(mt, OBS, xs, [300.0], 1.0)                       # warm-up
    a, pa = current_mem_mb(), peak_rss_mb()
    for _ in range(4): run_batch(mt, OBS, xs, [300.0], 1.0)
    b, pb = current_mem_mb(), peak_rss_mb(); x0m, x1m = (a, b) if a is not None and b is not None else (pa, pb)
    rate = (x1m - x0m) * 1024 / 2400 if x0m is not None and x1m is not None else None   # KB per (forward + backward) step
    out["memory_stability"] = {"numpy": np.__version__, "measure": "current" if a is not None else "peak", "growth_kb_per_step": rate,
                               "pass": rate is not None and rate < 1.0}
    sc = {**production.REGISTERED, "n_batches": 2, "batch": 3, "n_ref": 2, "nboot": 2000, "mode": "vmtest"}; ud, od = td / "cov_units", td / "cov_out"; od.mkdir(parents=True, exist_ok=True)
    G = np.random.default_rng(17)
    for u in production.registry(sc):                     # synthetic units with the registered shapes, every P0 and time
        K, B = len(u["times"]), u["B"]; T = np.array(u["times"]); arr = {"w": G.choice([-1.4, 1.4], B), "times": T}
        if u["kind"] == "main": arr.update(x0=G.normal(size=(6, B)), O=G.normal(0, 0.3, (K, 5, B)), dO=G.normal(0, 0.01, (K, 5, B)))
        else:
            o, d = G.normal(0, 0.3, (K, 5, B)), G.normal(0, 0.01, (K, 5, B)); arr.update(O_h=o, dO_h=d, O_h2=o, dO_h2=d + G.normal(0, 1e-9, (K, 5, B)))
        save_unit(ud, u["uid"], arr, dict(u, finite=True, code_fingerprint="synthetic", platform=sys.platform))
    cres = production.analyze(sc, ud, raw, mode="vmtest"); production.write_outputs(cres, od, refs, sc)
    rows = cres.get("rows", {}); sec = [r[o].get("qcle_note") for r in rows.values() for o in ("trace", "meanP") if r[o].get("qcle") is None]
    out["analysis_coverage_all_P0"] = {"status": cres["gate"]["status"], "rows": len(rows), "secondary_without_reference": len(sec),
                                       "outputs": sorted(p.name for p in od.iterdir()),
                                       "pass": cres["gate"]["status"] in ("PASS", "FAIL") and len(rows) == 24 and all(len(r) == 5 for r in rows.values())
                                               and {"results.json", "table.csv", "summary.md", "production_figure.png", "production_errors.png"} <= {p.name for p in od.iterdir()}}
    ok_res = {"nonfinite": [], "code_fingerprints": {"a": 3}, "gate": {"N1_fail": [], "consistency_fail": [], "single_code_fingerprint": True}}
    bad_res = {"nonfinite": ["u1"], "code_fingerprints": {"a": 1, "b": 2}, "gate": {"N1_fail": ["P30|2000"], "consistency_fail": [], "single_code_fingerprint": False}}
    f_ok, f_bad = production.infrastructure_failures(ok_res), production.infrastructure_failures(bad_res)
    out["test_mode_status"] = {"clean": f_ok, "faulty_keys": sorted(f_bad), "pass": f_ok == {} and sorted(f_bad) == ["N1 step-size check", "mixed code fingerprints", "non-finite units"]}
    out["PASS"] = all(v["pass"] for v in out.values() if isinstance(v, dict)); out["seconds"] = round(time.time() - t0, 1); return out
