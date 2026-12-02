#!/usr/bin/env python3
"""Matched-size comparison of cell selectors: hierarchical residual (V*) versus Legendre modal tails.

The value comparison in g09f_C7_costaware.py mixes two effects: the indicator cost and the size of the refined set
(Doerfler theta = 0.9 flags fewer cells on the tail energies than on the residual).  Here both selectors refine the
same number of cells:
  size k_t = |tail Doerfler set|:   residual top-k_t   versus the tail Doerfler set (B already in convflag runs)
  size k_r = |residual Doerfler set|: tail top-k_r      versus the residual Doerfler set (B already in cases runs)
For every set the realized benefit B of all four directions is evaluated (reference projection; never an input to
the selection).  Selection uses only start-of-step operational quantities.
Usage: g09f_C7_matched.py OUTDIR SET CASES_JSON CONVFLAG_JSON
"""
import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C7 as C7  # noqa: E402


def main():
    out, st, cases_json, conv_json = sys.argv[1:5]
    stored = {r["case"]["name"]: r for r in json.loads(pathlib.Path(cases_json).read_text())}
    conv = {c["name"]: c for c in json.loads(pathlib.Path(conv_json).read_text())["cases"]}
    M = C7.meshes(20, 4)
    m0, ms, J0s = M["m0"], M["ms"], M["J0s"]
    res = []
    for case in C7.oos_cases(st):
        nm = case["name"]
        F, a = np.asarray(case["F"], float), np.asarray(case["a"], float)
        Ls = C7.Op4(M["Ss"], C7.force_G(F, a))
        ref = C7.Reference((-4, 4, -4, 4), C7.NREF, C7.profile(case["kind"], case["width"]), case["centre"], case["W"], F, a)
        v = C7.project_trig(m0, ref.U0, C7.NREF, C7.X0)[0].ravel()
        R = (Ls @ C7.a4(J0s, v)).reshape(4, -1)
        R = R - C7.C6.apply4(J0s, C7.C6.apply4(J0s.T, R))
        par = m0.owner()[ms.ix0, ms.iy0]
        eta2 = np.bincount(par, weights=np.add.reduceat((R ** 2).sum(0), ms.offsets[:-1]), minlength=m0.ncell)
        tx, ty, _, _ = C7.legendre_tails(m0, v.reshape(4, -1))
        ord_res = [int(k) for k in np.argsort(-eta2, kind="stable")]
        ord_tail = [int(k) for k in np.argsort(-(tx + ty), kind="stable")]
        rflags, tflags = stored[nm]["flagged_cells"], conv[nm]["tail_flag_cells"]
        assert ord_res[:len(rflags)] == rflags, "residual order differs from the stored Doerfler set"
        kt, kr = len(tflags), len(rflags)
        row = {"name": nm, "tauLam": stored[nm]["tauLam"], "k_t": kt, "k_r": kr}
        for tag, cells in (("res_top_kt", ord_res[:kt]), ("tail_top_kr", ord_tail[:kr])):
            rec = C7.evaluate(case, flagged=cells)
            row[tag] = {"cells": cells, "cands": {c: {k: rec["cands"][c][k] for k in ("B", "dC", "nnz", "m", "rel_err")} for c in C7.ACT},
                        "conv_choice": rec["selection"]["choices"]["conv_tail"], "first_choice": rec["selection"]["choices"]["first"],
                        "best": rec["selection"]["best_true"]}
        row["tail_kt"] = {"cands": conv[nm]["cands_tailflag"], "conv_choice": conv[nm]["conv_full_choice"], "best": conv[nm]["oracle_tailflag"]}
        row["res_kr"] = {"cands": {c: {k: stored[nm]["cands"][c][k] for k in ("B", "dC", "nnz", "m", "rel_err")} for c in C7.ACT},
                         "conv_choice": stored[nm]["selection"]["choices"]["conv_tail"], "first_choice": stored[nm]["selection"]["choices"]["first"],
                         "best": stored[nm]["selection"]["best_true"]}

        def bestB(s):
            return max(s["cands"][c]["B"] for c in C7.ACT)
        res.append(row)
        print("%-30s tauLam %5.2f | k_t %3d: maxB res %+.3e tail %+.3e (ratio %.2f) | k_r %3d: maxB res %+.3e tail %+.3e (ratio %.2f)" % (
            nm, row["tauLam"], kt, bestB(row["res_top_kt"]), bestB(row["tail_kt"]), bestB(row["res_top_kt"]) / bestB(row["tail_kt"]),
            kr, bestB(row["res_kr"]), bestB(row["tail_top_kr"]), bestB(row["res_kr"]) / bestB(row["tail_top_kr"])), flush=True)
    pathlib.Path(out, f"g09f_C7_matched_{st}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
