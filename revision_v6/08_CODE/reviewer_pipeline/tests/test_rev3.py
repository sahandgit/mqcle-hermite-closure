"""REV3 self-tests (registration 02_ALGORITHMS/REV3_REGISTRATION.md, section 5, stage 1)."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from .. import rev3, rev3_pbme as PB, rev3_sens as SS

ROOT = Path(os.environ.get("REV3_ROOT", Path(__file__).resolve().parents[3])); PAPER = ROOT.parent
DAC = ROOT / "27_TULLY_DAC_ALL_METHODS"


def _g13cfg():
    import yaml
    return yaml.safe_load(Path(os.environ.get("REV3_G13_CONFIG", ROOT / "configs" / "g13ci_v1.yaml")).read_text())


def test_constants_and_registry():
    u = rev3.REGISTERED_UNITS; kinds = {k: sum(x["kind"] == k for x in u) for k in ("PJ10", "FO10", "DTC", "QREF", "SENSA", "SENSB")}
    assert len(u) == 41 and kinds == {"PJ10": 18, "FO10": 12, "DTC": 4, "QREF": 1, "SENSA": 1, "SENSB": 5}, kinds
    assert len({x["uid"] for x in u}) == 41
    S = PB.setup(PAPER, 10, 0.125)
    assert S["T"] == 6000.0 and S["n_steps"] == 48000 and S["base_seed"] == 20260819 and S["sigma_R"] == 1.0 and S["R0"] == -15.0 and S["init_state"] == 0
    seeds = [PB.chunk_seed(20260819, ci, 1_200_000, 200_000, 6)[0] for ci in range(6)]
    assert seeds == [20260819 + 1001 * ci for ci in range(6)], seeds
    # the archived production command line fixes the layout
    a = json.loads((PAPER / "results" / "raw" / "11_pbme_projected_P10.json").read_text())["metadata"]["config"]
    for k, v in (("n_samples", 1200000), ("chunk", 200000), ("n_seeds", 6), ("blocks_per_chunk", 40), ("n_save", 10), ("scheme", "sign_optimal"), ("dt", 0.5), ("seed", 20260819)):
        assert a[k] == v, (k, a[k])
    assert SS.CASES == ("DW", "DW_PBME", "DWshift", "DW0", "HOX") and SS.XC == 0.1 and SS.XS == -0.35
    assert {x["P0"]: x["mode"] for x in u if x["kind"] == "DTC"} == {30: "11c", 40: "11c", 70: "paired", 100: "11c"}     # Amendment A1
    return {"n_units": len(u), "seeds": seeds, "T": S["T"]}


def test_driver_reproduces_script11_and_20():
    """The unchanged scripts 11 and 20 on a reduced configuration vs the REV3 driver (chunks, assembly, focused slices)."""
    with tempfile.TemporaryDirectory() as td:
        t11, t20 = Path(td) / "t11.json", Path(td) / "t20.json"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
        r1 = subprocess.run([sys.executable, "-B", str(PAPER / "scripts" / "11_pbme_projected.py"), "--config", str(PAPER / "configs" / "tully_default.yaml"), "--P0", "30",
                             "--T", "60", "--n-samples", "4000", "--chunk", "1000", "--n-seeds", "2", "--blocks-per-chunk", "4", "--focused-samples", "2000", "--out", str(t11)],
                            cwd=str(PAPER), env=env, capture_output=True, text=True)
        assert r1.returncode == 0 and t11.exists(), r1.stdout[-2000:] + r1.stderr[-2000:]
        r2 = subprocess.run([sys.executable, "-B", str(PAPER / "scripts" / "20_focused_pbme_observables.py"), "--P0", "30", "--source", str(t11), "--out", str(t20)],
                            cwd=str(PAPER), env=env, capture_output=True, text=True)
        assert r2.returncode == 0 and t20.exists(), r2.stdout[-2000:] + r2.stderr[-2000:]
        ref, ref20 = json.loads(t11.read_text())["results"], json.loads(t20.read_text())["results"]
    prod = dict(PB.PROD, n_samples=4000, chunk=1000, n_seeds=2, blocks_per_chunk=4, focused_samples=2000)
    ch = [PB.run_pj_chunk(PAPER, 30, 0.5, ci, prod=prod, T=60) for ci in range(4)]
    res, B, cvB, A, cvA = PB.assemble_projected(ch, 4000, 2, 4)
    d = {}
    for grp, sub in (("diabatic", ("plain", "cv")), ("adiabatic", ("plain", "cv")), ("coherence", ("re", "im"))):
        for s in sub:
            for q in ("mean", "sem", "sd"): d[f"{grp}.{s}.{q}"] = rev3._maxdiff(res[grp][s][q], ref[grp][s][q])
    d["seed_replicates"] = max(rev3._maxdiff(a[k], b[k]) for a, b in zip(res["seed_replicates"], ref["seed_replicates"]) for k in ("final_populations", "sem", "final_populations_cv", "sem_cv"))
    for s in ("plain", "cv"): d[f"final.{s}"] = rev3._maxdiff(res["final"][s]["populations"], ref["final"][s]["populations"])
    for k in ("trace_drift", "energy_drift", "radius_drift", "fraction_negative_weight", "per_sample_sd_rho00_t0"):
        d[f"diag.{k}"] = rev3._maxdiff(res["diagnostics"][k]["per_chunk"], ref["diagnostics"][k]["per_chunk"])
    assert max(d.values()) == 0.0, d
    sl = [PB.run_fo_slice(PAPER, 30, 0.5, s, prod=prod, T=60) for s in range(4)]
    t, blocks, m, sm = PB.assemble_focused(sl)
    f = {"populations_vs_11": rev3._maxdiff(np.stack([m["rho11"], m["rho22"]], 1), ref["focused"]["populations"]),
         "populations_vs_20": rev3._maxdiff(np.stack([m["rho11"], m["rho22"]], 1), ref20["populations"]),
         "adiabatic_vs_20": rev3._maxdiff(np.stack([m["adiab_lower"], m["adiab_upper"]], 1), ref20["adiabatic_populations"]),
         "coherence_re_vs_20": rev3._maxdiff(m["re_rho12"], ref20["coherence_re"]), "coherence_im_vs_20": rev3._maxdiff(m["im_rho12"], ref20["coherence_im"]),
         "times": rev3._maxdiff(t, ref20["times"])}
    assert max(f.values()) <= 1e-13, f
    assert blocks["rho22"].shape[1] == 20
    return {"projected_max_abs_diff": max(d.values()), "focused": f}


def test_tangent_map():
    from ..g13ci_model import params_from, Traj2D, rhs_lean
    from ..g13ci_drivers import draw, ring2, N1S
    from ..g13ci import _seed, pf_times
    g13 = _g13cfg(); p = params_from(g13["model"]); R, P, th = draw(p, np.random.default_rng(5), 64); x = ring2(N1S, R, P, th); S = SS.Sys(p)
    e1 = float(np.max(np.abs(S.f(x) - rhs_lean(Traj2D(p), x))))
    J0 = np.repeat(np.eye(7)[:, :, None], x.shape[1], axis=2); A = S.jdot(x, J0); e2 = 0.0
    for c in range(7):
        dx = np.zeros_like(x); dx[c + 1] = 1e-6 * S.D[c]; fd = (S.f(x + dx) - S.f(x - dx))[1:] / 2e-6 / S.D[:, None]
        e2 = max(e2, float(np.max(np.abs(fd - A[:, c])) / max(1e-30, float(np.max(np.abs(A[:, c]))))))
    R, P, th = draw(p, np.random.default_rng(6), 200); x0 = ring2(N1S, R, P, th)
    a = SS.integrate(S, x0, [110.0, 330.0], h=1.0); b = SS.integrate(S, x0, [110.0, 330.0], h=0.5); e3 = float(np.max(np.abs(a["L2"] - b["L2"])))
    # forward states reproduce the production PQ unit O (batch 0)
    T = [float(t) for t in pf_times(g13)]; Bq = int(g13["pq"]["B"]); g, _ = _seed(g13, "PQ", 0); R, P, th = draw(p, g, Bq)
    with np.load(Path(os.environ.get("REV3_G13_UNITS", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_v1" / "units")) / "PQ_b00.npz") as u: O, th0 = u["O"], u["th0"]
    thk = (th[None, :] + 0.5 * np.pi * np.arange(4)[:, None]).ravel(); x0 = ring2(N1S, np.tile(R, (1, 4)), np.tile(P, (1, 4)), thk)
    r = SS.integrate(S, x0, T); e4 = float(np.max(np.abs(np.stack([r["p2"], r["re"], r["im"]], 1) - O)))
    # seam shift: xs = 0 is the benchmark; xs != 0 moves b_z only
    S2 = SS.Sys(p, -0.35); e5 = float(np.max(np.abs((S2.f(x) - S.f(x))[[0, 4, 5, 6, 7]])))
    assert e1 == 0.0 and e2 < 1e-6 and e3 < 1e-5 and e4 < 1e-10 and np.array_equal(th, th0) and e5 == 0.0, (e1, e2, e3, e4, e5)
    return {"rhs_vs_rhs_lean": e1, "jdot_vs_fd_rel": e2, "logJ_h_vs_h2": e3, "pq_b00_O": e4, "seam_shift_nuclear_force_unchanged": e5}


def test_qref_archived():
    rows = {r["P0"]: r for r in rev3.run_qref(PAPER, DAC)}
    r10 = rows[10]
    assert r10["strang_boundary_mass_R"] == 1.0920938854095625e-05 and r10["strang_boundary_mass_P"] == 1.571741787536653e-05, r10
    assert r10["strang_checks_failed"] == ["gateL.boundary_mass_P", "gateL.boundary_mass_R"], r10["strang_checks_failed"]
    assert set(r10["rk4_checks_failed"]) == {"qcle_grid.energy_conservation", "qcle_grid.boundary_mass_R", "qcle_grid.boundary_mass_P", "qcle_grid.spatial_refinement"}, r10["rk4_checks_failed"]
    assert rows[20]["strang_source"] == "13_P20_wide_momentum_box.json" and rows[100]["rk4_checks_failed"] == ["qcle_grid.rk4_measured_order"]
    assert all(rows[p]["gh_checks_failed"] == [] for p in rows) and all(rows[p]["strang_checks_failed"] == [] for p in rows if p != 10)
    assert [rows[p]["n_common_strang_gh"] for p in rev3.MOMENTA] == [41, 21, 41, 11, 2, 21]
    return {p: {"u_ref": rows[p]["u_ref"], "strang_minus_gh_rho22": rows[p]["max_abs_strang_minus_gh"]["rho22"]} for p in rows}


def test_dtc_11c_smoke():
    from .. import rev1
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "dtc.json"; rc = rev1.dt_tully_run(PAPER, 100, out, 200, 10, Path(td) / "dtc.log")
        assert rc == 0 and out.exists(), (Path(td) / "dtc.log").read_text()[-2000:]
        ev = rev1.dt_tully_eval(out, DAC / "P100" / "pbme_projected.csv", rev3.RATIO_MAX)
    assert np.isfinite(ev["ratio_max"]) and ev["T"] == 600.0
    return {"ratio_max": ev["ratio_max"], "abs_diff": ev["abs_diff_rho11_rho22"]}


def test_dtc_paired_matches_11c():
    """Amendment A1: the REV3 paired driver reproduces 11c's pair statistics at P0 = 30 (where 11c runs)."""
    from .. import rev1
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "dtc30.json"; rc = rev1.dt_tully_run(PAPER, 30, out, 200, 10, Path(td) / "dtc30.log")
        assert rc == 0 and out.exists(), (Path(td) / "dtc30.log").read_text()[-2000:]
        ref = json.loads(out.read_text())["results"]["regimes"]["30.0"]
    rec = PB.run_dtc_paired(PAPER, 30, 2000.0, 200, 10)["results"]["regimes"]["30.0"]
    pa, pb = rec["pairs"]["0.5->0.25"], ref["pairs"]["0.5->0.25"]
    d = {k: rev3._maxdiff(pa[k], pb[k]) for k in ("final_population_difference", "sem_of_the_difference")}
    d["time_series_L2"] = abs(pa["time_series_L2"] - pb["time_series_L2"]); d["T"] = abs(rec["T"] - ref["T"])
    d["runs"] = max(rev3._maxdiff(rec["runs"][k][q], ref["runs"][k][q]) for k in ("0.5", "0.25") for q in ("final_populations", "sem", "energy_drift", "reversibility"))
    assert max(d.values()) <= 1e-15, d
    r70 = PB.run_dtc_paired(PAPER, 70, 857.5, 40, 4)["results"]["regimes"]["70.0"]
    assert r70["runs"]["0.5"]["times"][-1] == 857.5 and r70["runs"]["0.25"]["times"][-1] == 857.5
    return {"max_abs_diff": max(d.values()), "p70_final_time": r70["runs"]["0.5"]["times"][-1]}


def test_reproduction_fields_on_archive():
    """Section 3.A.2 on the archived records themselves: every compared field exists and differs by 0."""
    a11 = json.loads((PAPER / "results" / "raw" / "11_pbme_projected_P10.json").read_text(encoding="utf-8"))
    a20 = json.loads((PAPER / "results" / "raw" / "20_focused_pbme_observables_P10.json").read_text(encoding="utf-8"))
    f, g = np.array(a11["results"]["focused"]["populations"]), a20["results"]
    m = {"rho11": f[:, 0], "rho22": f[:, 1], "adiab_lower": np.array(g["adiabatic_populations"])[:, 0], "adiab_upper": np.array(g["adiabatic_populations"])[:, 1],
         "re_rho12": np.array(g["coherence_re"]), "im_rho12": np.array(g["coherence_im"])}
    r = rev3.reproduction(a11["results"], (np.array(g["times"]), None, m, None), a11, a20)
    assert r["reproduced"] and max(r["max_abs_diff"].values()) == 0.0 and len(r["max_abs_diff"]) == 22, r
    return {"n_fields": len(r["max_abs_diff"])}


def _fake_units(T=60.0, c=1e-3, e0=1e-7, noise=1e-4, nchunk=6, bpc=4, nf_slices=4, bps=5):
    """Synthetic PJ10/FO10 units with a known step error delta(dt) = c dt^2 (t/T) on rho22 and adiab_upper (identical noise at every dt)."""
    U = {}
    for dt in rev3.DTS:
        tt = np.arange(0.0, T + 1e-9, 10 * dt); g = tt / T; dl = c * dt * dt
        for ci in range(nchunk):
            nz = noise * np.sin(np.outer(tt, 0.37 + 0.11 * np.arange(bpc)) + 1.3 * ci + np.arange(bpc)[None, :])   # identical at common times for every dt
            br = np.zeros((tt.size, bpc, 2, 2), complex); ba = np.zeros((tt.size, bpc, 2))
            br[..., 1, 1] = (dl * g[:, None] + nz * g[:, None]) * nchunk / (nchunk * bpc); br[..., 0, 0] = (1 - dl * g[:, None]) * nchunk / (nchunk * bpc)
            ba[..., 1] = br[..., 1, 1].real; ba[..., 0] = br[..., 0, 0].real
            U[f"PJ10_{rev3.DTAG[dt]}_c{ci}"] = ({"seed_group": ci, "diag": {k: e0 * dt * dt if k == "energy_drift" else 0.0 for k in ("trace_t0", "trace_drift", "energy_drift", "radius_drift", "fraction_negative_weight", "per_sample_sd_rho00_t0")}},
                                                {"times": tt, "block_rho": br, "block_adiabatic": ba})
        for s in range(nf_slices):
            nz = noise * np.sin(np.outer(tt, 0.29 + 0.07 * np.arange(bps)) + 0.7 * s + np.arange(bps)[None, :])
            pops = np.zeros((tt.size, bps, 2)); pops[..., 1] = dl * g[:, None] + nz * g[:, None]; pops[..., 0] = 1 - pops[..., 1]
            U[f"FO10_{rev3.DTAG[dt]}_s{s}"] = ({}, {"times": tt, "populations": pops, "adiabatic_populations": pops.copy(), "coherence_re": np.zeros((tt.size, bps)),
                                                   "coherence_im": np.zeros((tt.size, bps)), "trace": np.ones((tt.size, bps))})
    return U


def test_analysis_synthetic():
    T, c = 60.0, 1e-3; U = _fake_units(T=T, c=c)
    cfg = {"p10": {"P0": 10.0, "prod_overrides": {"n_samples": 24, "chunk": 4, "n_seeds": 6, "blocks_per_chunk": 4, "focused_samples": 20}}}
    out, tables, series = rev3.analysis_p10(U, cfg, {"dac": None, "arch11": None})
    d_true = c * (0.25 ** 2 - 0.125 ** 2)                      # d(0.25, 0.125) at t = T; the noise cancels in the pairs
    assert out["order"]["p"] == 2 and abs(out["order"]["energy_drift_ratio_median"]["0.5/0.25"] - 4) < 1e-12, out["order"]
    mb = out["C2"]["per_obs"]["rho22"]["max_B"]
    assert abs(mb - d_true / 3) < 1e-12, (mb, d_true / 3)
    pr = [r for r in tables["paired"] if r["branch"] == "projected" and r["pair"] == "0.25-0.125" and r["obs"] == "rho22"]
    assert all(abs(r["d"] - d_true * r["t"] / T) < 1e-12 and r["se"] < 1e-12 for r in pr) and {r["t"] for r in pr} == set(np.arange(0, T + 1e-9, 5.0))
    pf_ = [r for r in tables["paired"] if r["branch"] == "focused" and r["pair"] == "0.5-0.25" and r["obs"] == "rho22"]
    assert all(abs(r["d"] - c * (0.25 - 0.0625) * r["t"] / T) < 1e-12 for r in pf_)
    p1, _, _ = rev3.order_choice({"a": np.array([2.0, 2.1]), "b": np.array([2.0])}, np.array([]))
    p2, _, _ = rev3.order_choice({"a": np.array([4.0]), "b": np.array([3.9])}, np.array([0.8, 1.0]))
    assert p1 == 1 and p2 == 1
    assert "pbme_projected_P010_d0125.csv" in series and "pbme_focused_P010_d050.csv" in series
    return {"d_true": d_true, "max_B": mb, "n_paired_rows": len(tables["paired"])}


ALL = [test_constants_and_registry, test_driver_reproduces_script11_and_20, test_tangent_map, test_qref_archived, test_dtc_11c_smoke, test_dtc_paired_matches_11c,
       test_reproduction_fields_on_archive, test_analysis_synthetic]
