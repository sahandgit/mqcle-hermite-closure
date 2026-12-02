#!/usr/bin/env python3
"""Fully conventional pipeline and operator-count inputs for the C7 cost model.

(1) Conventional flagging: Doerfler (theta = 0.9, as for the residual) on per-cell Legendre tail energies of the
    start-of-step state v = P0 u0 (O(ndof), no operator applications), then the modal-tail direction rule.
    evaluate(case, flagged=tail_flags) supplies the realized benefit B of every candidate on that flagged set.
(2) Overlap of the tail-flagged and residual-flagged cell sets.
(3) nnz of the coarse-to-candidate injections J_a (residual-flagged candidates, as used by the indicators) and the
    V* flag-residual operator components, so that every indicator cost can be counted rather than timed.
The Fourier/trigonometric reference only enters through B (evaluation), never through flags or choices.
Usage: g09f_C7_convflag.py OUTDIR SET CASES_JSON
"""
import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C7 as C7  # noqa: E402


def doerfler(eta2, theta):
    order = np.argsort(-eta2, kind="stable")
    cum = np.cumsum(eta2[order])
    return [int(k) for k in order[:int(np.searchsorted(cum, theta * cum[-1]) + 1)]]


def main():
    out, st, cases_json = sys.argv[1], sys.argv[2], sys.argv[3]
    stored = {r["case"]["name"]: r for r in json.loads(pathlib.Path(cases_json).read_text())}
    M = C7.meshes(20, 4)
    m0, ms = M["m0"], M["ms"]
    n_star = M["Ss"][0].shape[0]
    flag_parts = {"nnz_Ss": [int(S.nnz) for S in M["Ss"]], "nnz_J0s": int(M["J0s"].nnz), "n_star_scalar": int(n_star),
                  "n0_scalar": int(m0.ndof)}
    # flag residual = a4(J0s, v) + Op4(Ls) + apply4(J0s^T) + apply4(J0s): 12 nnz(J0s) + 4 sum nnz(S*_j) + 2*16 n*
    flag_parts["flag_cost"] = 12 * flag_parts["nnz_J0s"] + 4 * sum(flag_parts["nnz_Ss"]) + 32 * n_star
    res = {"flag_parts": flag_parts, "cases": []}
    for case in C7.oos_cases(st):
        nm = case["name"]
        old = stored[nm]
        ref = C7.Reference((-4, 4, -4, 4), C7.NREF, C7.profile(case["kind"], case["width"]), case["centre"], case["W"],
                           np.asarray(case["F"], float), np.asarray(case["a"], float))
        v = C7.project_trig(m0, ref.U0, C7.NREF, C7.X0)[0]
        tx, ty, _, _ = C7.legendre_tails(m0, v.reshape(4, -1))
        tflags = doerfler(tx + ty, case.get("theta", 0.9))
        rflags = old["flagged_cells"]
        inter = len(set(tflags) & set(rflags))
        J_res = {act: int(C7.injection(m0, m0.refine({k: tup for k in rflags})).nnz) for act, tup in C7.ACT.items()}
        rec = C7.evaluate(case, flagged=tflags)
        cands = {c: {k: rec["cands"][c][k] for k in ("B", "dC", "nnz", "m", "m_half", "ndof", "rel_err")} for c in C7.ACT}
        for act, tup in C7.ACT.items():
            cands[act]["nnz_J"] = int(C7.injection(m0, m0.refine({k: tup for k in tflags})).nnz)
        sel = rec["selection"]
        row = {"name": nm, "tauLam": rec["tauLam"], "n_tail_flags": len(tflags), "n_res_flags": len(rflags),
               "overlap_frac_of_res": inter / len(rflags), "jaccard": inter / len(set(tflags) | set(rflags)),
               "keep_rel_err": rec["keep_rel_err"], "keep_check_vs_stored": abs(rec["keep_err_abs_sq"] - old["keep_err_abs_sq"]),
               "conv_full_choice": sel["choices"]["conv_tail"], "oracle_tailflag": sel["best_true"], "cands_tailflag": cands,
               "nnz_J_resflag": J_res, "tail_flag_cells": tflags}
        ch = row["conv_full_choice"]
        res["cases"].append(row)
        print("%-30s tauLam %5.2f flags tail %3d res %3d overlap %.2f jac %.2f | conv_full %s B %+.2e dC %.2e | res-flag conv %s B %+.2e | oracle(tail) %s" % (
            nm, rec["tauLam"], len(tflags), len(rflags), row["overlap_frac_of_res"], row["jaccard"], ch, cands[ch]["B"],
            cands[ch]["dC"], old["selection"]["choices"]["conv_tail"], old["cands"][old["selection"]["choices"]["conv_tail"]]["B"],
            row["oracle_tailflag"]), flush=True)
    pathlib.Path(out, f"g09f_C7_convflag_{st}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
