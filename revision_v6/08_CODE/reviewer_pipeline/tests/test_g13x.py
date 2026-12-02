"""Self-tests of G13-2D-CI Amendment A5 (stage 1 of g13x_cli).  Each test returns a small record or raises.
Environment: G13X_G13_UNITS (the verified G13 unit directory) and G13X_G13_CONFIG (configs/g13ci_v1.yaml), set by stage 1."""
import json, os, shutil, tempfile
from pathlib import Path
import numpy as np
import yaml
from reviewer_pipeline import g13x
from reviewer_pipeline.g13ci_model import params_from
from reviewer_pipeline.g13ci_qcle import Grid4D, Strang4D, initial_field, observables, _expi, _nyq0

ROOT = Path(__file__).resolve().parents[3]


def _cfg():
    return yaml.safe_load(Path(os.environ.get("G13X_G13_CONFIG", ROOT / "configs" / "g13ci_v1.yaml")).read_text())


def _units(): return Path(os.environ.get("G13X_G13_UNITS", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_v1" / "units"))


def _grid(cfg, sh):
    b = cfg["box"]; return Grid4D((-b["x"], b["x"]), sh[0], (-b["y"], b["y"]), sh[1], (-b["Px"], b["Px"]), sh[2], (-b["Py"], b["Py"]), sh[3])


def test_expi_pair_equals_expi():
    """The shared-phase pair against two calls of the registered _expi (CI node and Nyquist-zeroed modes included)."""
    cfg = _cfg(); p = params_from(cfg["model"]); out = {}
    for sh, dt in (((17, 9, 13, 7), 1.0), ((16, 8, 12, 8), 0.5)):
        g = _grid(cfg, sh); X, Y = g.bcast(0, g.x), g.bcast(1, g.y); KX, KY = g.bcast(2, _nyq0(g.kPx)), g.bcast(3, _nyq0(g.kPy))
        bx, bz = p.bvec(X, Y); f0 = KX * p.Vx(X, 1) + KY * p.Vy(Y, 1)
        args = (bx - 0.5 * KY * p.lam, bz - 0.5 * KX * p.kappa, bx + 0.5 * KY * p.lam, bz + 0.5 * KX * p.kappa)
        A = _expi(-dt, -0.5 * f0, args[0], args[1]) + _expi(+dt, +0.5 * f0, args[2], args[3]); P = g13x.expi_pair(dt, f0, *args)
        d = max(float(np.max(np.abs(u - v))) for u, v in zip(A, P[0] + P[1])); out[str(sh)] = {"max_abs_diff": d, "bitwise": d == 0.0}
        assert d <= 1e-15, out
    return out


def test_slab_equals_strang4d_small_grids():
    """A5 acceptance (i): field and observables after 25 steps, several partitions (single points to one block), <= 1e-12."""
    cfg = _cfg(); p = params_from(cfg["model"]); out = {}
    for sh, dt in (((16, 8, 12, 8), 1.0), ((15, 9, 13, 7), 0.5), ((20, 10, 16, 6), 1.0)):
        g = _grid(cfg, sh); r0 = initial_field(g, p); a = Strang4D(p, g, dt).advance(r0.copy(), 25); oa = observables(p, g, a)
        for cb in (1, 64 * sh[0] * sh[1] * 3, 160 * sh[2] * sh[3] * sh[1] * 2, 2 ** 30):
            s = g13x.StrangSlab(p, g, dt, chunk_bytes=cb).advance(r0.copy(), 25)
            df = float(np.max(np.abs(a - s))); do = max(abs(oa[k] - v) for c in (1, 4, None) for k, v in g13x.observables_slab(p, g, s, chunk=c).items())
            out[f"{sh} dt {dt} chunk {cb}"] = [df, do]; assert df <= 1e-12 and do <= 1e-12, (sh, cb, df, do)
    return {"max_field_diff": max(v[0] for v in out.values()), "max_obs_diff": max(v[1] for v in out.values()), "cases": len(out)}


def test_slab_reproduces_qs_base_on_gf():
    """A5 acceptance (ii): base grid Gf = 96x40x64x40, dt 1, against the native-Windows unit QS_base at t = 11 and 22, <= 1e-10."""
    cfg = _cfg(); p = params_from(cfg["model"]); g = _grid(cfg, cfg["qs"]["variants"]["base"]["grid"])
    with np.load(_units() / "QS_base.npz") as z: ref = {k: z[k] for k in z.files}
    rho = initial_field(g, p); S = g13x.StrangSlab(p, g, 1.0, workers=2); d = {}
    o = g13x.observables_slab(p, g, rho); d[0] = max(abs(o[k] - ref[k][0]) for k in g13x.SCALARS)
    for j in (1, 2):
        S.advance(rho, 11); assert abs(ref["t"][j] - 11.0 * j) < 1e-9
        o = g13x.observables_slab(p, g, rho); d[11 * j] = max(abs(o[k] - ref[k][j]) for k in g13x.SCALARS)
    assert max(d.values()) <= 1e-10, d
    return {f"t={t}": v for t, v in d.items()}


def test_checkpoint_roundtrip_and_rejection():
    d = Path(tempfile.mkdtemp()); st = (np.arange(4 * 6 * 5 * 4 * 3) * (1 + 1j)).reshape(4, 6, 5, 4, 3)
    try:
        g13x.ck_save(d, "QX_t", st, 3, {"t": [0.0, 11.0]}, "k1"); g13x.ck_save(d, "QX_t", st * 2, 4, {"t": [0.0, 11.0, 22.0]}, "k1")
        got = g13x.ck_load(d, "QX_t", "k1", st.shape, np.complex128); assert got[0] == 4 and np.array_equal(got[2], st * 2) and got[1]["t"][-1] == 22.0
        assert not (d / "ckpt" / "QX_t.s00003.npy").exists()                                        # superseded state retired
        assert g13x.ck_load(d, "QX_t", "other key", st.shape, np.complex128) is None                 # wrong key -> restart, files kept as .bad
        assert any(f.name.startswith("QX_t.ckpt.json.bad") for f in (d / "ckpt").iterdir())
        g13x.ck_save(d, "QX_u", st, 5, {}, "k1"); f = d / "ckpt" / "QX_u.s00005.npy"; b = bytearray(f.read_bytes()); b[-1] ^= 1; f.write_bytes(bytes(b))
        assert g13x.ck_load(d, "QX_u", "k1", st.shape, np.complex128) is None                        # corrupted state -> restart
        g13x.ck_save(d, "QX_v", st, 6, {}, "k1"); g13x.finish_ckpt(d, "QX_v")
        assert (d / "ckpt" / "QX_v.ckpt.json.done").exists() and not (d / "ckpt" / "QX_v.s00006.npy").exists()
        a = np.arange(3 * 5 * 7, dtype=np.complex128).reshape(3, 5, 7) * (1 - 2j); g13x.save_npy(d / "s.npy", a, nbytes=48)
        assert np.array_equal(np.load(d / "s.npy"), a) and np.array_equal(g13x.load_npy(d / "s.npy", nbytes=80), a)    # standard .npy, any slab
        np.save(d / "t.npy", a); assert np.array_equal(g13x.load_npy(d / "t.npy", nbytes=32), a)
        f = d / "s.npy"; f.write_bytes(f.read_bytes()[:-16])
        try: g13x.load_npy(f); raise AssertionError("truncated file accepted")
        except EOFError: pass
    finally: shutil.rmtree(d, ignore_errors=True)
    return {"ok": True}


def test_pf_seeds_and_dense_grid():
    """The PF draws are those of the PF units, and the dense output times leave the registered integration grid unchanged."""
    from reviewer_pipeline.g13ci import _seed, pf_times
    from reviewer_pipeline.util import choose_h
    from reviewer_pipeline.cct import uniform_grid
    cfg = _cfg(); seeds = []
    for b in range(int(cfg["pf"]["batches"])):
        s = _seed(cfg, "PF", b)[1]; m = json.loads((_units() / f"PF_b{b:02d}.json").read_text()); assert int(m["seed"]) == s, b; seeds.append(s)
    t37 = pf_times(cfg); td = [round(11.0 * j, 9) for j in range(1, 101)]; assert set(t37) <= set(td)
    h37, hd = choose_h(t37, 1.0), choose_h(td, 1.0); g37, gd = uniform_grid(t37, h37)[0], uniform_grid(td, hd)[0]
    assert h37 == hd and np.array_equal(g37, gd)
    return {"seeds_match": len(seeds), "h": h37, "grid_points": len(gd)}


def test_pf_dense_reproduces_registered_outputs_small_N():
    """run_pf_forward with the dense times reproduces the 37-time call bitwise at the 37 times (same draws, N = 64)."""
    from reviewer_pipeline.g13ci import _seed, pf_times
    from reviewer_pipeline.g13ci_drivers import run_pf_forward
    cfg = _cfg(); p = params_from(cfg["model"]); t37 = pf_times(cfg); td = [round(11.0 * j, 9) for j in range(1, 101)]
    a = run_pf_forward(p, 64, t37, _seed(cfg, "PF", 3)[0])["obs"]; b = run_pf_forward(p, 64, td, _seed(cfg, "PF", 3)[0])["obs"]
    d = float(np.max(np.abs(b[[td.index(t) for t in t37]] - a))); assert d <= 1e-12, d
    return {"max_abs_diff": d}


def test_analysis_rules():
    ts = np.arange(0.0, 110.0, 11.0); u = {o: np.full(10, 1e-3) for o in g13x.EOBS}
    assert g13x.window(ts, u) == 99.0
    u["re"][6] = 0.006; assert g13x.window(ts, u) == 55.0
    u["p2"][0] = 0.01; assert g13x.window(ts, u) == 0.0
    assert g13x.cat(0.001, 0.001, 0.001) == "A" and g13x.cat(0.02, 0.001, 0.001) == "B" and g13x.cat(0.006, 0.001, 0.0) == "U"
    rng = np.random.default_rng(1); x = rng.normal(size=(3, 2, 1000)); parts = [x[..., :300], x[..., 300:650], x[..., 650:]]
    bs = [{"mean": a.mean(-1), "M2": ((a - a.mean(-1)[..., None]) ** 2).sum(-1), "n": np.array(a.shape[-1])} for a in parts]
    m, se, n = g13x.pool(bs); assert n == 1000 and np.allclose(m, x.mean(-1)) and np.allclose(se, x.std(-1, ddof=1) / np.sqrt(1000))
    return {"ok": True}


ALL = [test_expi_pair_equals_expi, test_slab_equals_strang4d_small_grids, test_checkpoint_roundtrip_and_rejection, test_analysis_rules,
       test_pf_seeds_and_dense_grid, test_pf_dense_reproduces_registered_outputs_small_N, test_slab_reproduces_qs_base_on_gf]
