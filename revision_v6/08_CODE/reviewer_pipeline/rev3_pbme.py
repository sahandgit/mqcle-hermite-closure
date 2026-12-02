"""REV3 P10 PBME (registration 02_ALGORITHMS/REV3_REGISTRATION.md, sections 2 and 3.A): the paper's projected-density PBME and focused
PBME on the paper's own ensembles (scripts/11_pbme_projected.py seeds, chunk and block layout, sampler, propagator, read-out; the focused
ensemble of script 11 with the observables of script 20), one chunk / focused slice per unit.  Assembly replicates script 11."""
import sys
from pathlib import Path
import numpy as np

PROD = {"config": "configs/tully_default.yaml", "n_samples": 1_200_000, "chunk": 200_000, "n_seeds": 6, "blocks_per_chunk": 40,
        "focused_samples": 200_000, "n_save": 10, "scheme": "sign_optimal"}
FO_SLICES, FO_BLOCKS_PER_SLICE = 4, 5


def _src(paper):
    s = str(Path(paper) / "src")
    if s not in sys.path: sys.path.insert(0, s)


def setup(paper, P0, dt, config=PROD["config"]):
    """Everything script 11 derives from its arguments (P0, dt, the config)."""
    _src(paper)
    from mqcle.io import load_config
    from mqcle.benchmark_regimes import regime_for
    from mqcle.models import build_model
    from mqcle.types import TraceConvention
    cfg = load_config(str(Path(paper) / config)); ic = cfg["initial_conditions"]
    hbar, mass = float(cfg["hbar"]), float(cfg["mass"]); conv = TraceConvention(cfg["trace_convention"])
    model = build_model(cfg["model"], mass=mass); P0 = float(P0); R0 = float(ic["R0"]); sigma_R = float(hbar / (2.0 * (P0 / 20.0)))
    reg = regime_for(P0); T = float(reg.T if reg is not None else 2.0 * mass * abs(R0) / P0); dt = float(dt)
    return {"cfg": cfg, "hbar": hbar, "mass": mass, "conv": conv, "model": model, "P0": P0, "R0": R0, "sigma_R": sigma_R, "T": T, "dt": dt,
            "n_steps": int(round(T / dt)), "init_state": int(ic["init_state"]), "base_seed": int(cfg["seed"])}


def chunk_seed(base_seed, ci, n_samples, chunk, n_seeds):
    """Script 11: n_chunks = n_samples // chunk, chunks_per_seed = n_chunks // n_seeds, seed = base_seed + 1000 * (ci // chunks_per_seed) + ci."""
    chunk = min(int(chunk), int(n_samples)); n_chunks = int(n_samples) // chunk; cps = n_chunks // int(n_seeds); g = ci // cps
    return base_seed + 1000 * g + ci, g, chunk, n_chunks


def run_pj_chunk(paper, P0, dt, ci, prod=PROD, T=None):
    """Chunk ci of script 11's loop (seed = base_seed + 1000 g + ci, g = ci // chunks_per_seed)."""
    S = setup(paper, P0, dt, prod["config"])
    if T is not None: S["T"] = float(T); S["n_steps"] = int(round(S["T"] / S["dt"]))
    from mqcle.propagation import sample_projected_ensemble, propagate_pbme_projected_ensemble
    seed, g, chunk, n_chunks = chunk_seed(S["base_seed"], ci, prod["n_samples"], prod["chunk"], prod["n_seeds"]); rng = np.random.default_rng(seed)
    ens = sample_projected_ensemble(rng, chunk, nstates=S["model"].nstates, init_state=S["init_state"], R0=S["R0"], P0=S["P0"],
                                    sigma_R=S["sigma_R"], hbar=S["hbar"], seed=seed, scheme=prod["scheme"])
    h = propagate_pbme_projected_ensemble(ens, S["model"], S["dt"], S["n_steps"], hbar=S["hbar"], convention=S["conv"], n_save=int(prod["n_save"]),
                                          n_blocks=int(prod["blocks_per_chunk"]))
    tr = np.real([r["trace"] for r in h.records]); b0 = np.real(np.diagonal(h.arrays["block_rho"][0], axis1=-2, axis2=-1)); nb = b0.shape[0]
    diag = {"trace_t0": float(tr[0]), "trace_drift": float(np.max(np.abs(tr - tr[0]))), "energy_drift": float(h.records[-1]["energy_drift"]),
            "radius_drift": float(h.records[-1]["mapping_radius_drift"]), "fraction_negative_weight": float(ens.meta["signed_weight_fraction_negative"]),
            "per_sample_sd_rho00_t0": float(np.std(nb * b0[:, 0], ddof=1) * np.sqrt(chunk / nb))}
    arrays = {"times": np.asarray(h.times, float), "block_rho": np.asarray(h.arrays["block_rho"]), "block_adiabatic": np.asarray(h.arrays["block_adiabatic"])}
    meta = {"seed": int(seed), "seed_group": int(g), "chunk": chunk, "n_chunks": n_chunks, "dt": S["dt"], "T": S["T"], "n_steps": S["n_steps"], "diag": diag,
            "P0": S["P0"], "R0": S["R0"], "sigma_R": S["sigma_R"], "base_seed": S["base_seed"]}
    return arrays, meta


def run_fo_slice(paper, P0, dt, s, prod=PROD, T=None, n_slices=FO_SLICES, bps=FO_BLOCKS_PER_SLICE):
    """Focused slice s of script 11's focused branch: rng = default_rng(base_seed), sample_matched_ensemble(rng, nf, ...); trajectories
    [s nf/n_slices, (s+1) nf/n_slices) in bps consecutive blocks, each propagated with propagate_pbme_ensemble and uniform weights."""
    S = setup(paper, P0, dt, prod["config"])
    if T is not None: S["T"] = float(T); S["n_steps"] = int(round(S["T"] / S["dt"]))
    from mqcle.propagation import sample_matched_ensemble, propagate_pbme_ensemble
    from mqcle.types import Ensemble
    nf = int(prod["focused_samples"]); rngf = np.random.default_rng(S["base_seed"])
    e = sample_matched_ensemble(rngf, nf, nstates=S["model"].nstates, init_state=S["init_state"], R0=S["R0"], P0=S["P0"], sigma_R=S["sigma_R"], hbar=S["hbar"])
    per = nf // n_slices; bs = per // bps
    if per * n_slices != nf or bs * bps != per: raise ValueError("focused slicing must divide the ensemble")
    keys = ("populations", "adiabatic_populations", "coherence_re", "coherence_im", "trace")
    out = {k: [] for k in keys}; times = None
    for b in range(bps):
        a0 = s * per + b * bs; a1 = a0 + bs
        sub = Ensemble(R=e.R[a0:a1], P=e.P[a0:a1], x=e.x[a0:a1], weights=np.full(bs, 1.0 / bs), meta=dict(e.meta))
        h = propagate_pbme_ensemble(sub, S["model"], S["dt"], S["n_steps"], hbar=S["hbar"], convention=S["conv"], n_save=int(prod["n_save"]))
        times = np.asarray(h.times, float)
        out["populations"].append(np.array([r["populations"] for r in h.records])); out["adiabatic_populations"].append(np.array([r["adiabatic_populations"] for r in h.records]))
        out["coherence_re"].append(np.array([r["coherence_re"] for r in h.records])); out["coherence_im"].append(np.array([r["coherence_im"] for r in h.records]))
        out["trace"].append(np.real(np.array([r["trace"] for r in h.records])))
    arrays = {"times": times, **{k: np.stack(v, 1) for k, v in out.items()}}            # (n_t, bps, ...)
    meta = {"slice": int(s), "n_slices": n_slices, "blocks": bps, "block_size": bs, "nf": nf, "dt": S["dt"], "T": S["T"], "n_steps": S["n_steps"]}
    return arrays, meta


# ------------------------------------------------------------------------------------------------------------------------- assembly
def _block_stats(blocks, n_blocks=None):
    b = np.asarray(blocks); total = b.shape[1]; k = total if n_blocks is None else int(n_blocks); sub = b[:, :k]; means = total * sub
    mean = means.mean(axis=1); sd = means.std(axis=1, ddof=1) if k > 1 else np.zeros_like(mean); sem = sd / np.sqrt(k)
    return {"mean": mean, "sd": sd, "sem": sem, "ci_lo": mean - 1.96 * sem, "ci_hi": mean + 1.96 * sem, "n_blocks": k}


def _stats(blocks, n_blocks=None):
    st = _block_stats(blocks, n_blocks); return {k: (np.real(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


def assemble_projected(chunks, n_samples, n_seeds, bpc, init_state=0, nstates=2):
    """chunks: list over ci of (arrays, meta) in chunk order.  Returns (results dict as script 11 for the replicated fields, B, cvB, A, cvA)."""
    n_chunks = len(chunks); rho0 = np.zeros((nstates, nstates), dtype=np.complex128); rho0[init_state, init_state] = 1.0
    B = np.concatenate([c[0]["block_rho"] for c in chunks], axis=1) / n_chunks; A = np.concatenate([c[0]["block_adiabatic"] for c in chunks], axis=1) / n_chunks
    seed_of_block = np.concatenate([[c[1]["seed_group"]] * int(bpc) for c in chunks]); Btot = B.shape[1]; block_size = n_samples // Btot
    cvB = B - B[0][None] + rho0[None, None] / Btot; cvA = A - A[0][None] + np.real(np.diagonal(rho0))[None, None] / Btot
    diag = {}
    for k in chunks[0][1]["diag"]:
        v = [c[1]["diag"][k] for c in chunks]; diag[k] = {"min": float(np.min(v)), "max": float(np.max(v)), "per_chunk": v}
    res = {"times": chunks[0][0]["times"].tolist(), "n_samples": int(n_samples), "n_blocks": int(Btot), "block_size": int(block_size), "n_seeds": int(n_seeds),
           "diagnostics": diag,
           "diabatic": {"plain": _stats(np.real(np.diagonal(B, axis1=-2, axis2=-1))), "cv": _stats(np.real(np.diagonal(cvB, axis1=-2, axis2=-1)))},
           "adiabatic": {"plain": _stats(A), "cv": _stats(cvA)},
           "coherence": {"re": _stats(np.real(B[..., 0, 1])), "im": _stats(np.imag(B[..., 0, 1]))}}
    reps = []
    for g in range(int(n_seeds)):
        sel = seed_of_block == g; nb = int(sel.sum())
        st = _block_stats(np.real(np.diagonal(B[:, sel] * Btot / nb, axis1=-2, axis2=-1))); stc = _block_stats(np.real(np.diagonal(cvB[:, sel] * Btot / nb, axis1=-2, axis2=-1)))
        reps.append({"seed_group": g, "n_samples": int(nb * block_size), "final_populations": np.real(st["mean"][-1]).tolist(), "sem": np.real(st["sem"][-1]).tolist(),
                     "final_populations_cv": np.real(stc["mean"][-1]).tolist(), "sem_cv": np.real(stc["sem"][-1]).tolist()})
    res["seed_replicates"] = reps
    st = _block_stats(np.real(np.diagonal(B, axis1=-2, axis2=-1))); stc = _block_stats(np.real(np.diagonal(cvB, axis1=-2, axis2=-1)))
    fin, sem = np.real(st["mean"][-1]), np.real(st["sem"][-1]); finc, semc = np.real(stc["mean"][-1]), np.real(stc["sem"][-1])
    res["final"] = {"plain": {"populations": fin.tolist(), "sem": sem.tolist()}, "cv": {"populations": finc.tolist(), "sem": semc.tolist()}}
    return res, B, cvB, A, cvA


def projected_block_estimators(B, cvB, A, cvA):
    """Per-block estimators (n_t, 240) of the registered observables (block_statistics convention: total x block)."""
    tot = B.shape[1]; d = lambda X: tot * X
    return {"rho11": d(np.real(cvB[..., 0, 0])), "rho22": d(np.real(cvB[..., 1, 1])), "adiab_lower": d(cvA[..., 0]), "adiab_upper": d(cvA[..., 1]),
            "re_rho12": d(np.real(B[..., 0, 1])), "im_rho12": d(np.imag(B[..., 0, 1]))}


def assemble_focused(slices):
    """slices: list over s of (arrays, meta).  Block means (n_t, 20, ...) and the full-ensemble means (mean over equal blocks)."""
    cat = lambda k: np.concatenate([s[0][k] for s in slices], axis=1)
    blocks = {"rho11": cat("populations")[..., 0], "rho22": cat("populations")[..., 1], "adiab_lower": cat("adiabatic_populations")[..., 0],
              "adiab_upper": cat("adiabatic_populations")[..., 1], "re_rho12": cat("coherence_re"), "im_rho12": cat("coherence_im"), "trace": cat("trace")}
    means = {k: v.mean(axis=1) for k, v in blocks.items()}; sems = {k: v.std(axis=1, ddof=1) / np.sqrt(v.shape[1]) for k, v in blocks.items()}
    return slices[0][0]["times"], blocks, means, sems


# ------------------------------------------------------------------------------------------------------------------------- DTC_P70 (A1)
def run_dtc_paired(paper, P0, T, n, nb, dts=(0.5, 0.25), save_interval=5.0, rev_steps=400):
    """Amendment A1: script 11c's paired time-step check at an explicit T (11c's own ensemble, propagator, pair statistics and
    `_reversibility`), returned in 11c's record layout {'results': {'regimes': {P0: ...}}}."""
    import importlib.util, time
    S = setup(paper, P0, dts[0])
    from mqcle.propagation import sample_projected_ensemble, propagate_pbme_projected_ensemble, block_statistics
    spec = importlib.util.spec_from_file_location("rev3_s11c", str(Path(paper) / "scripts" / "11c_pbme_timestep_convergence.py"))
    m11c = importlib.util.module_from_spec(spec); spec.loader.exec_module(m11c)
    seed = S["base_seed"] + int(P0); rng = np.random.default_rng(seed)
    ens = sample_projected_ensemble(rng, int(n), nstates=S["model"].nstates, init_state=S["init_state"], R0=S["R0"], P0=S["P0"], sigma_R=S["sigma_R"],
                                    hbar=S["hbar"], seed=seed)
    runs = {}
    for dt in dts:
        n_steps = int(round(float(T) / dt)); n_save = max(1, int(round(save_interval / dt))); t0 = time.perf_counter()
        h = propagate_pbme_projected_ensemble(ens, S["model"], dt, n_steps, hbar=S["hbar"], convention=S["conv"], n_save=n_save, n_blocks=int(nb))
        runs[dt] = {"times": list(h.times), "n_steps": n_steps, "blocks": h.arrays["block_rho"], "energy_drift": float(h.records[-1]["energy_drift"]),
                    "mapping_radius_drift": float(h.records[-1]["mapping_radius_drift"]),
                    "reversibility": m11c._reversibility(ens, S["model"], dt, int(rev_steps), S["hbar"], S["conv"]), "wall_time_s": round(time.perf_counter() - t0, 1)}
        st = block_statistics(np.real(np.diagonal(runs[dt]["blocks"], axis1=-2, axis2=-1)))
        runs[dt]["final_populations"] = np.real(st["mean"][-1]).tolist(); runs[dt]["sem"] = np.real(st["sem"][-1]).tolist()
    pairs = {}
    for a, b in zip(dts[:-1], dts[1:]):
        ba = np.real(np.diagonal(runs[a]["blocks"], axis1=-2, axis2=-1)); bb = np.real(np.diagonal(runs[b]["blocks"], axis1=-2, axis2=-1))
        ta, tb = np.array(runs[a]["times"]), np.array(runs[b]["times"]); m = min(ba.shape[0], bb.shape[0])
        if not np.allclose(ta[:m], tb[:m], atol=1e-9): raise RuntimeError(f"save times do not line up: {ta[-3:]} vs {tb[-3:]}")
        d = ba[:m] - bb[:m]; std = block_statistics(d); dfin = np.abs(np.real(std["mean"][-1])); dsem = np.real(std["sem"][-1])
        l2 = float(np.sqrt(np.trapezoid(np.sum(np.real(std["mean"]) ** 2, axis=1), ta[:m]) / max(ta[m - 1] - ta[0], 1e-300)))
        ratio = float(np.max(dfin) / max(float(np.max(np.real(runs[b]["sem"]))), 1e-300))
        pairs[f"{a}->{b}"] = {"final_population_difference": dfin.tolist(), "sem_of_the_difference": dsem.tolist(), "time_series_L2": l2,
                              "difference_over_single_run_sem": ratio, "difference_resolved_above_its_own_noise": bool(np.max(dfin) > 2.0 * np.max(dsem))}
    reg = {"P0": S["P0"], "T": float(T), "sigma_R": S["sigma_R"], "runs": {str(k): {kk: vv for kk, vv in v.items() if kk != "blocks"} for k, v in runs.items()},
           "pairs": pairs, "observed_order": None}
    return {"results": {"regimes": {str(S["P0"]): reg}}, "metadata": {"driver": "REV3 Amendment A1 (11c pair statistics at T)", "seed": int(seed), "n_samples": int(n),
                                                                     "n_blocks": int(nb), "save_interval": float(save_interval)}}
