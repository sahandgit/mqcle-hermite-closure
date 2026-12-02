"""REV1 self-tests (run by stage 1 of rev1_cli; plain functions, no pytest needed)."""
import numpy as np
from reviewer_pipeline import rev1


def test_orbit_means_node_major_per_batch():
    """Columns k*B + j of one batch: the orbit mean of draw j averages nodes k = 0..3 of that draw only."""
    B, nt, no = 5, 3, 2; val = np.arange(4 * B)[None, None, :] + 100.0 * np.arange(nt)[:, None, None] + 0 * np.arange(no)[None, :, None]
    m = rev1.orbit_means(val); k = np.arange(4)[:, None] * B + np.arange(B)[None, :]
    assert np.allclose(m[0, 0], k.mean(0)) and m.shape == (nt, no, B)


def test_concatenated_batches_need_per_batch_grouping():
    """The defect of the as-run analysis: reshaping two concatenated batches as one mixes draws of different batches."""
    b1, b2 = np.arange(8.0)[None, None], np.arange(8.0, 16.0)[None, None]
    good = np.concatenate([rev1.orbit_means(b1), rev1.orbit_means(b2)], -1); bad = rev1.orbit_means(np.concatenate([b1, b2], -1))
    assert np.allclose(good.ravel(), [3, 4, 11, 12]) and not np.allclose(bad.ravel(), good.ravel())


def test_streaming_moments():
    g = np.random.default_rng(1); x = g.normal(size=(3, 2, 1000)); M = rev1.Moments()
    for c in np.split(x, [100, 450, 999], axis=-1): M.add(c)
    assert np.allclose(M.m, x.mean(-1)) and np.allclose(M.var(), x.var(-1, ddof=1)) and M.n == 1000


def test_categories_and_kish():
    assert rev1.cat(0.0, 0.001, 0.0) == "A" and rev1.cat(0.02, 0.001, 0.0) == "B" and rev1.cat(0.004, 0.002, 0.0) == "U"
    assert abs(rev1.kish(np.ones(50)) - 50) < 1e-12 and abs(rev1.kish(np.r_[1.0, np.zeros(9)]) - 1) < 1e-12


def test_focused_symbol_bound():
    """With sum_k(r_k^2 + p_k^2) = 4 the symbol matrix (1/2)zz^dagger - I/2 has eigenvalues -1/2 and 3/2 (registration item 2)."""
    g = np.random.default_rng(2)
    for _ in range(200):
        z = g.normal(size=2) + 1j * g.normal(size=2); z *= 2.0 / np.linalg.norm(z); rho = 0.5 * np.outer(z, z.conj()) - 0.5 * np.eye(2)
        w = np.linalg.eigvalsh(rho); assert np.allclose(w, [-0.5, 1.5]) and abs(rho[0, 1].real) <= 1 + 1e-12 and abs(rho[0, 1].imag) <= 1 + 1e-12


def test_dt_ci_short_paired_run():
    """Paired runs share the initial ensemble: the step difference vanishes at t = 0 and stays small over 22 a.u."""
    import yaml
    from pathlib import Path
    from reviewer_pipeline.g13ci_model import params_from
    root = Path(rev1.__file__).resolve().parents[2]; p = params_from(yaml.safe_load((root / "configs/g13ci_v1.yaml").read_text())["model"])
    r = rev1.dt_ci(p, 40, 4, 7, 1100.0, None, 0.1, t_end=22.0)
    assert r["times"] == [11.0, 22.0] and all(np.isfinite(r[o]["max_abs_diff"]) and r[o]["max_abs_diff"] < 1e-3 for o in rev1.EOBS)
