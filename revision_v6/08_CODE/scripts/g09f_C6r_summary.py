#!/usr/bin/env python3
"""Summarize the resolved C6 (g09f_C6r.py run outputs) and the structural checks into tables.

Usage: g09f_C6r_summary.py OUTDIR STRUCT_JSON SCAN_JSON RUN_JSON [RUN_JSON ...]
Writes OUTDIR/g09f_C6r_summary.md and OUTDIR/g09f_C6r_summary.json.  Reads only; computes nothing new
beyond ratios and rankings of recorded numbers.
"""
import json
import pathlib
import sys


def f(x, fmt="%.2e"):
    return "—" if x is None else (x if isinstance(x, str) else fmt % x)


def main():
    out, sj, cj, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    S = json.loads(pathlib.Path(sj).read_text())
    C = json.loads(pathlib.Path(cj).read_text())
    R = [json.loads(pathlib.Path(p).read_text()) for p in runs]
    md, js = [], {"structural_pass": S["pass"], "chosen_base": C["chosen"], "forces": {}}
    md.append("# G09-F C6 on a resolved, locally refined anisotropic mesh\n")
    # structural
    md.append("## Structural checks (tiny meshes, dense)\n")
    md.append("| mesh | cells | hanging segs x/y | brute | Galerkin | neg. control | JᵀJ−I | skew | trace | σ/‖S‖ min |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in S["meshes"].items():
        md.append("| %s | %d | %d/%d | %s | %s | %s | %s | %s | %s | %.2f |" % (
            name, r["ncell"], r["nonconforming_segments"][0], r["nonconforming_segments"][1],
            f(max(r["brute_rel_x"], r["brute_rel_y"]), "%.1e"), f(max(r["galerkin_rel_x"], r["galerkin_rel_y"]), "%.1e"),
            f(max(r["negative_control_galerkin_rel_x"], r["negative_control_galerkin_rel_y"]), "%.1e"), f(r["JtJ_minus_I"], "%.1e"),
            f(max(r["skew_rel_x"], r["skew_rel_y"]), "%.1e"), f(max(r["trace_rows_rel_x"], r["trace_rows_rel_y"]), "%.1e"),
            min(r["sigma_cert_over_norm_x"], r["sigma_cert_over_norm_y"])))
    o = S["operators_summary"]
    md.append("\nOperators (5 forces × 2 meshes): skew ≤ %.1e, Chebyshev vs expm ≤ %.1e, Λ_bf/‖L‖ ∈ [%.3f, %.3f], Λ_G06/‖L‖ ≤ %.3f." % (
        o["max_skew_rel"], o["max_cheb_vs_expm"], o["min_lam_bf_over_norm"], o["max_lam_bf_over_norm"], o["max_lam_g06_over_norm"]))
    for name, r in S["formulation"].items():
        md.append("Formulation %s: Galerkin L0 %.1e, La %.1e; Pythagoras %.1e; P0r* %.1e; capture identity %.1e; two-level E/(τ‖Dv‖) = %s." % (
            name, r["galerkin_L0_rel"], r["galerkin_La_rel"], r["pyth_gap"], r["P0r"], r["capture_identity"],
            ", ".join("%.4f@τ=%g" % (x["E_over_first"], x["tau"]) for x in r["two_level"])))
    d = S["degeneracy"]
    md.append("Degeneracy: G06 Λ jumps ×%.4f between ε=0 and ε=1e-12 (rotated s1=s2); basis-free ×%.6f; all certified: %s." % (
        d["g06_jump_eps0_to_1e-12"], d["bf_jump_eps0_to_1e-12"], d["pass"]))
    md.append("Tensor equivalence: %s. Hermite sector: %s.\n" % (S["tensor_equivalence"]["pass"], S["sector"].get("pass")))
    # scan
    md.append("## Base scan (max over 5 forces, τ = %.3g)\n" % C["tau"])
    md.append("| base N0,p0 | max e_tot | max (m+1)·nnz |")
    md.append("|---|---|---|")
    for k, v in C["bases"].items():
        md.append("| %s | %.3e | %.3e |" % (k.replace("_", ", p="), v["_max_e_tot"], v["_max_C_pred"]))
    md.append("\nChosen: %s (cheapest with every force ≤ %.0e).\n" % (C["chosen"], C["target"]))
    # per force
    for r in R:
        fn = r["force"]
        g = r["geometry"]
        md.append("## %s: F = %s, s = (%.4g, %.4g), vH = (%.4f, %.4f) → screen %s\n" % (
            fn, r["F"], g["s"][0], g["s"][1], g["vH"]["x"], g["vH"]["y"], g["screen_direction"]))
        k = r["keep"]
        md.append("keep: ndof %d, m %d (G06 Λ would give %d), Λ_bf/‖L‖ %.3f, e_own %.3e, e_inj %.3e; V*: ndof %d, m %d, ‖L*J0v‖/‖r*‖ = %.0f.\n" % (
            k["ndof"], k["m"], k["m_if_g06"], k["lam_bf_over_actual"], k["err_own"]["e_tot"], k["err_inj"]["e_tot"],
            r["star"]["ndof"], r["star"]["m"], r["star"]["amplification_LJv_over_r"]))
        fj = {"formulation_max": r["formulation_max"], "errors_max": r["errors_max"], "target_met": r["target_met"], "theta": {}}
        for th, tr in r["theta"].items():
            s = tr["summary"]
            kt = tr["keep_timing"]["t_prop"]
            md.append("θ = %s: %d flagged cells (%.0f%% of ‖r*‖²); keep t = %.4f s (IQR %.1f%%, n %d)\n" % (
                th, tr["flagged"], 100 * tr["flagged_fraction_r2"], kt["median"], 100 * kt["rel_iqr"], kt["n"]))
            md.append("| action | g_a | m | nnz | Δ(m+1)nnz | t median s (IQR%) | Δt s | e_own | e_inj | E₂/(τg) @τ…τ/256 | (E*₀²−E*ₐ²)/Δ² |")
            md.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for a, c in tr["cands"].items():
                w = s["rows"][a]
                seq = "/".join("%.2f" % x["two_level_over_first_order"] for x in c["tau_sequence"] if x["two_level_over_first_order"])
                md.append("| %s | %.2e | %d | %d | %.2e | %.4f (%.1f) | %s%s | %.3e | %.3e | %s | %s |" % (
                    a, c["g"], c["m"], c["nnz"], w["dC_pred"], c["t_prop"]["median"], 100 * c["t_prop"]["rel_iqr"],
                    f(w["dt_meas"], "%.4f"), "" if w["dt_resolved"] else "*", c["err_own"]["e_tot"], c["err_inj"]["e_tot"], seq,
                    f(w["semi_sq_reduction_over_Delta2"], "%.2f")))
            md.append("\nbest by capture **%s**, score (pred) **%s**, score (meas) **%s**; best error own %s / inj %s; "
                      "best benefit per s own **%s** / inj **%s**; screen %s contains score-best %s, own-best %s, inj-best %s; "
                      "Spearman(score_pred, benefit_own) %.2f, (score_pred, benefit_inj) %.2f; decision cost exhaustive %.4f s vs screened %.4f s (keep step %.4f s).\n" % (
                          s["best_capture"], s["best_score_pred"], s["best_score_meas"], s["best_error_own"], s["best_error_inj"],
                          s["best_benefit_own_per_s"], s["best_benefit_inj_per_s"], s["screen"], s["screen_contains_best_score_pred"],
                          s["screen_contains_best_benefit_own"], s["screen_contains_best_benefit_inj"],
                          s["spearman_score_pred_vs_benefit_own_per_s"], s["spearman_score_pred_vs_benefit_inj_per_s"],
                          s["decision_cost"]["exhaustive_s"], s["decision_cost"]["screened_s"], s["decision_cost"]["keep_prop_s"]))
            cs = [w["c_time_per_unit_cost"] for w in s["rows"].values()] + [kt["median"] / k["C_pred"]]
            fj["theta"][th] = {"best": {x: s[x] for x in ("best_capture", "best_score_pred", "best_score_meas", "best_error_own",
                                                          "best_error_inj", "best_benefit_own_per_s", "best_benefit_inj_per_s")},
                               "screen_hits": [s["screen_contains_best_score_pred"], s["screen_contains_best_benefit_own"],
                                               s["screen_contains_best_benefit_inj"]],
                               "time_per_unit_cost_spread": max(cs) / min(cs), "decision_cost": s["decision_cost"]}
        fm = r["formulation_max"]
        md.append("Formulation on the resolved meshes: Pythagoras %.1e; capture identity %.1e of ‖r*‖ (= %.1e of ‖L*J0v‖); "
                  "directional-V* identity %.1e of ‖L*J0v‖; P0r* %.1e; skew %.1e; trace rows %.1e; JᵀJ−I %.1e; projection consistency %.1e; "
                  "trace drift within the Chebyshev tail: %s. Max errors own %.3e, inj %.3e (target ≤ 1e-3: %s). Keep timing drift between θ blocks: %s.\n" % (
                      fm["pyth_gap_rel"], fm["capture_identity_rel"], fm["capture_identity_rel_LJv"], fm["dir_star_identity_rel_LJv"],
                      fm["P0r_rel"], fm["skew_rel"], fm["trace_rows_rel"], fm["JtJ_minus_I"], fm["projection_consistency_rel"],
                      fm["trace_drift_all_within_tail"], r["errors_max"]["own"], r["errors_max"]["inj"], r["target_met"],
                      ", ".join("%.4f" % x for x in r["keep_drift_check"])))
        js["forces"][fn] = fj
    pathlib.Path(out, "g09f_C6r_summary.md").write_text("\n".join(md) + "\n")
    pathlib.Path(out, "g09f_C6r_summary.json").write_text(json.dumps(js, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
