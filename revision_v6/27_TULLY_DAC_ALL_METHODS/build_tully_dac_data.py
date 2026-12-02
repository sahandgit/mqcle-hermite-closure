"""Builds 27_TULLY_DAC_ALL_METHODS: every method for Tully's dual avoided crossing (the submitted paper's model, initial state, six
momenta and end times) as plain CSV time series per momentum, with coverage checks, provenance and checksums.
Read-only inputs: ../results/raw (submitted paper; never modified) and 13_PIPELINE_RESULTS/g12g/results_g12g.json (PF-CCT, G12-G A2).
v2 (2026-11-22): PBME label read from the JSON (n_samples, n_seeds; v1 said 10^6 for all), P10 two-grid and quantum-source diagnostics in
coverage.json["checks"], provenance notes for the P10 Strang file; the CSV outputs are those of v1 (v1 kept in
06_LOCAL_EXECUTION/session_records/superseded/S20261122-02_DAC_v1).
Usage (from revision_v6):  python -B 27_TULLY_DAC_ALL_METHODS/build_tully_dac_data.py"""
import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import h5py
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; RAW = ROOT.parent / "results" / "raw"; PROV = ROOT.parent / "results" / "PROVENANCE.md"
G12G = ROOT / "13_PIPELINE_RESULTS" / "g12g" / "results_g12g.json"
COARSE = ROOT.parent / "results" / "failed" / "P10_2048x1024_20260829" / "07_coefficient_propagation_P10.h5"; ACC = RAW / "07c_p10_refinement_acceptance.json"
FIELDS = ["coef_populations", "coef_adiabatic_populations", "coef_coherence_re", "coef_coherence_im",
          "se_populations", "se_adiabatic_populations", "se_coherence_re", "se_coherence_im"]
TEND = {10: 6000.0, 20: 3000.0, 30: 2000.0, 40: 1500.0, 70: 857.5, 100: 600.0}
REG = {10: [2400, 3000, 3600, 6000], 20: [1200, 1500, 1800, 3000], 30: [800, 1000, 1200, 2000], 40: [600, 750, 900, 1500], 70: [343, 428.75, 514.5, 857.5], 100: [240, 300, 360, 600]}
POP = ["rho11", "rho22", "adiab_lower", "adiab_upper", "re_rho12", "im_rho12"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, header, cols):
    cols = [np.asarray(c, float) for c in cols]; n = len(cols[0]); assert all(len(c) == n for c in cols), path
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for i in range(n): w.writerow([repr(float(c[i])) for c in cols])
    return {"file": path.name, "n_t": n, "t_first": float(cols[0][0]), "t_last": float(cols[0][-1]), "finite": bool(all(np.isfinite(c).all() for c in cols)), "columns": header}


def read_csv(path):
    with open(path, newline="") as f: rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def checks():
    """Diagnostics, not acceptance tests: P10 fine (4096x2048) vs coarse (2048x1024) Strang run over the complete history, the 07c
    two-grid acceptance as recorded, and the two quantum sources (10_schrodinger runs.finest, se_* of the Strang file) at common instants."""
    out = {}
    with h5py.File(RAW / "07_coefficient_propagation_P10.h5", "r") as fh, h5py.File(COARSE, "r") as ch:
        assert np.array_equal(fh["coef_t"][:], ch["coef_t"][:]) and np.array_equal(fh["se_t"][:], ch["se_t"][:])
        out["P10_two_grid_max_abs_change"] = {k: float(np.max(np.abs(fh[k][:] - ch[k][:]))) for k in FIELDS}
    a = json.loads(ACC.read_text()); r = a["results"]
    out["P10_07c_acceptance"] = {"all_passed": a["all_passed"], "max_population_linf_over_time": r["max_population_linf_over_time"],
                                 "population_error_budget": r["population_error_budget"], "failed_fine_checks_preserved": r["failed_fine_checks_preserved"]}
    q = {}
    for P0 in TEND:
        f, g = read_csv(OUT / f"P{P0:03d}" / "quantum_finest.csv"), read_csv(OUT / f"P{P0:03d}" / "quantum_strang_grid.csv")
        j = np.clip(np.searchsorted(g["t"], f["t"]), 0, len(g["t"]) - 1); m = np.abs(g["t"][j] - f["t"]) < 1e-9
        q[str(P0)] = {"n_common": int(m.sum()), **{k: float(np.max(np.abs(f[k][m] - g[k][j[m]]))) for k in ("rho11", "rho22", "adiab_lower", "adiab_upper")}}
    out["quantum_finest_vs_strang_grid_max_abs_diff"] = q
    return out


def provenance():
    st = {}
    for line in PROV.read_text(encoding="utf-8").splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) > 8 and f[1].startswith("`raw/"): st[f[1].strip("`")[4:]] = f[-3]
    return st


def main():
    PS = provenance(); G = json.loads(G12G.read_text()); cells = {(c["P0"], c["t"]): c for c in G["cells"]}; cov = {}; src = {}
    for P0, T in TEND.items():
        d = OUT / f"P{P0:03d}"; d.mkdir(exist_ok=True); cv = cov[P0] = {}
        fq = "13_P20_wide_momentum_box.h5" if P0 == 20 else f"07_coefficient_propagation_P{P0}.h5"
        with h5py.File(RAW / fq, "r") as h:
            t, p, a = h["coef_t"][:], h["coef_populations"][:], h["coef_adiabatic_populations"][:]
            cv["qcle_strang"] = write(d / "qcle_strang.csv", ["t"] + POP, [t, p[:, 0], p[:, 1], a[:, 0], a[:, 1], h["coef_coherence_re"][:], h["coef_coherence_im"][:]])
            t, p, a = h["se_t"][:], h["se_populations"][:], h["se_adiabatic_populations"][:]
            cv["quantum_strang_grid"] = write(d / "quantum_strang_grid.csv", ["t"] + POP, [t, p[:, 0], p[:, 1], a[:, 0], a[:, 1], h["se_coherence_re"][:], -h["se_coherence_im"][:]])
        cv["qcle_strang"]["source"] = cv["quantum_strang_grid"]["source"] = fq
        q = json.loads((RAW / f"10_schrodinger_convergence_P{P0}.json").read_text())["results"]["runs"]["finest"]; p, a = np.array(q["populations"]), np.array(q["adiabatic_populations"])
        cv["quantum_finest"] = write(d / "quantum_finest.csv", ["t", "rho11", "rho22", "adiab_lower", "adiab_upper"], [q["times"], p[:, 0], p[:, 1], a[:, 0], a[:, 1]])
        cv["quantum_finest"]["source"] = f"10_schrodinger_convergence_P{P0}.json (runs.finest)"
        hst = json.loads((RAW / f"07g_gh_coefficient_propagation_P{P0}.json").read_text())["results"]["history"]
        col = lambda k, i=None: [e[k] if i is None else e[k][i] for e in hst]
        cv["qcle_gh_coefficients"] = write(d / "qcle_gh_coefficients.csv", ["t"] + POP + ["physical_frame_residual"],
                                           [col("t"), col("populations", 0), col("populations", 1), col("adiabatic_populations", 0), col("adiabatic_populations", 1),
                                            col("coherence_re"), col("coherence_im"), col("physical_frame_residual")])
        cv["qcle_gh_coefficients"]["source"] = f"07g_gh_coefficient_propagation_P{P0}.json"
        with h5py.File(RAW / f"10b_qcle_grid_crosscheck_P{P0}.h5", "r") as h:
            p, a = h["grid_populations"][:], h["grid_adiabatic_populations"][:]
            cv["qcle_rk4_crosscheck"] = write(d / "qcle_rk4_crosscheck.csv", ["t"] + POP, [h["grid_t"][:], p[:, 0], p[:, 1], a[:, 0], a[:, 1], h["grid_coherence_re"][:], h["grid_coherence_im"][:]])
        cv["qcle_rk4_crosscheck"]["source"] = f"10b_qcle_grid_crosscheck_P{P0}.h5"
        r = json.loads((RAW / f"11_pbme_projected_P{P0}.json").read_text())["results"]
        dm, ds = np.array(r["diabatic"]["cv"]["mean"]), np.array(r["diabatic"]["cv"]["sem"]); am, asm = np.array(r["adiabatic"]["cv"]["mean"]), np.array(r["adiabatic"]["cv"]["sem"])
        cr, ci = r["coherence"]["re"], r["coherence"]["im"]
        hdr = ["t"] + [x for o in POP for x in (o, o + "_sem")]
        cv["pbme_projected"] = write(d / "pbme_projected.csv", hdr, [r["times"], dm[:, 0], ds[:, 0], dm[:, 1], ds[:, 1], am[:, 0], asm[:, 0], am[:, 1], asm[:, 1],
                                                                     cr["mean"], cr["sem"], ci["mean"], ci["sem"]])
        cv["pbme_projected"]["source"] = (f"11_pbme_projected_P{P0}.json (populations: control-variate readout results.*.cv; coherence: plain mean; "
                                          f"n_samples = {r['n_samples']}, n_seeds = {r['n_seeds']})")
        f = json.loads((RAW / f"20_focused_pbme_observables_P{P0}.json").read_text())["results"]; p, a = np.array(f["populations"]), np.array(f["adiabatic_populations"])
        cv["pbme_focused"] = write(d / "pbme_focused.csv", ["t"] + POP, [f["times"], p[:, 0], p[:, 1], a[:, 0], a[:, 1], f["coherence_re"], f["coherence_im"]])
        cv["pbme_focused"]["source"] = f"20_focused_pbme_observables_P{P0}.json"
        ts = sorted(t for (P, t) in cells if P == P0); rows = [cells[(P0, t)]["obs"] for t in ts]; cols, hdr = [ts], ["t"]
        for o, nm in (("p2", "rho22"), ("p_up", "adiab_upper"), ("re_c12", "re_rho12"), ("im_c12", "im_rho12")):
            hdr += [f"pf_pbme_{nm}", f"pf_pbme_{nm}_se", f"pf_cct_{nm}", f"pf_cct_{nm}_se", f"qcle_{nm}", f"u_Q_{nm}"]
            cols += [[x[o]["pbme_ref"]["mean"] for x in rows], [x[o]["pbme_ref"]["se"] for x in rows], [x[o]["cct"] for x in rows], [x[o]["cct_se"] for x in rows],
                     [x[o]["qcle"] for x in rows], [x[o]["u_Q"] for x in rows]]
        cv["pf_cct"] = write(d / "pf_cct.csv", hdr, cols); cv["pf_cct"]["source"] = "13_PIPELINE_RESULTS/g12g/results_g12g.json (G12-G A2, native Windows)"
        for k, v in cv.items():
            names = [s.split(" ")[0] for s in [v["source"]]]; v["provenance_status"] = PS.get(names[0], PS.get(names[0].replace(".h5", ".json"), "n/a (revision pipeline)"))
            v["covers_0_to_T"] = bool(abs(v["t_last"] - T) < 1e-6 and (abs(v["t_first"]) < 1e-12 or k == "pf_cct"))
        for s in {v["source"].split(" ")[0] for v in cv.values()}:
            p = (RAW / s) if (RAW / s).exists() else (ROOT / s)
            if p.exists(): src[str(p.relative_to(ROOT.parent))] = sha(p)
    chk = checks(); tg, acc, qc = chk["P10_two_grid_max_abs_change"], chk["P10_07c_acceptance"], chk["quantum_finest_vs_strang_grid_max_abs_diff"]["10"]
    cov[10]["qcle_strang"]["provenance_note"] = (
        f"07c two-grid acceptance of the populations: max change {acc['max_population_linf_over_time']:.2e} <= budget {acc['population_error_budget']:.2e} "
        f"(all_passed={acc['all_passed']}); diagnostic only, not an acceptance test: max change of Re/Im rho12 {tg['coef_coherence_re']:.1e}/"
        f"{tg['coef_coherence_im']:.1e}, adiabatic populations {tg['coef_adiabatic_populations']:.1e}")
    cov[10]["quantum_strang_grid"]["provenance_note"] = (
        f"the failed sentinels belong to the coefficient-QCLE phase-space grid; the se_* fields are identical on both grids (max change "
        f"{max(tg[k] for k in FIELDS if k.startswith('se_')):.1e}) and match 10_schrodinger runs.finest at {qc['n_common']} common times to "
        f"{max(qc['rho22'], qc['adiab_upper']):.1e}")
    for p in (COARSE, ACC): src[str(p.relative_to(ROOT.parent))] = sha(p)
    reg = [r for r in G["single_algorithm"]["rows"] if r["obs"] == "p2"]
    with open(OUT / "pf_cct_registered_gate_cells.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["P0", "t", "source", "pf_cct_rho22_minus_qcle", "se", "category", "label_vs_pf_pbme", "paper_pbme_rho22_minus_qcle"])
        for r in reg: w.writerow([r["P0"], r["t"], r["source"], r["eC_pf"], r["eC_pf_se"], r["category"], r["label_vs_pf_pbme"], r["eP_paper"]])
    src[str(G12G.relative_to(ROOT.parent))] = sha(G12G)
    (OUT / "coverage.json").write_text(json.dumps({"version": 2, "momenta": {str(k): v for k, v in cov.items()}, "checks": chk, "source_sha256": src}, indent=1))
    ok = all(v["finite"] and v["covers_0_to_T"] for c in cov.values() for v in c.values())
    print(json.dumps({"momenta": len(cov), "files": sum(len(c) for c in cov.values()), "all_finite_and_cover_0_to_T": ok,
                      "flags": {f"P{P}:{k}": v["provenance_status"] for P, c in cov.items() for k, v in c.items() if v["provenance_status"] not in ("pass", "n/a (revision pipeline)")},
                      "notes": {f"P10:{k}": cov[10][k]["provenance_note"] for k in ("qcle_strang", "quantum_strang_grid")}}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
