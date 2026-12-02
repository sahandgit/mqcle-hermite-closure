#!/usr/bin/env python3
"""Diagnostic: roundoff entries near the structural-zero threshold of g09f_aniso._clean (|T| < 1e-14 max|T|).

The VM replay and the cloud replica assemble h-refined candidates with slightly different nnz (VM up to 0.24% fewer)
while every m, flagged set and selection agrees.  This script records, for one case and all four candidates, the
distribution of |T_ab|/max|T| over every block passed to _clean, so that the number of entries whose fate is decided
by roundoff (within a factor 10 of the threshold) can be compared across hosts.
It also counts stored entries of the assembled scalar blocks S_x, S_y and of L below 1e-12 and 1e-14 of their
maximum (entries that are roundoff of structural zeros not routed through _clean).
Usage: g09f_C7_diag_clean.py OUTDIR CASE_NAME CASES_JSON
"""
import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C7 as C7  # noqa: E402

A = C7.sys.modules[C7.AMesh.__module__]
RAT = []
_orig = A._clean


def _rec(T):
    T = np.array(T, dtype=float)
    mx = np.abs(T).max()
    if mx > 0:
        r = np.abs(T[T != 0]) / mx
        RAT.append(r[r < 1e-11])
    return _orig(T)


A._clean = _rec


def main():
    out, name, cj = sys.argv[1], sys.argv[2], sys.argv[3]
    rec = next(r for r in json.loads(pathlib.Path(cj).read_text()) if r["case"]["name"] == name)
    case = C7.find_case(name)
    F, a = np.asarray(case["F"], float), np.asarray(case["a"], float)
    m0 = C7.meshes(20, 4)["m0"]
    res = {"case": name, "flagged": len(rec["flagged_cells"]), "cands": {}}
    for act, tup in C7.ACT.items():
        RAT.clear()
        ma = m0.refine({k: tup for k in rec["flagged_cells"]})
        S = C7.assemble(ma)
        L = C7.force_op(S, C7.force_G(F, a))
        r = np.concatenate(RAT) if RAT else np.zeros(0)
        ad = np.abs(L.data)
        sd = [np.abs(Sj.tocsr().data) for Sj in S]
        res["cands"][act] = {"nnz": int(L.nnz), "nnz_recorded_in_cases_json": rec["cands"][act]["nnz"],
                             "L_entries_below_1e-12_max": int((ad < 1e-12 * ad.max()).sum()),
                             "L_entries_below_1e-14_max": int((ad < 1e-14 * ad.max()).sum()),
                             "S_nnz": [int(x.size) for x in sd],
                             "S_entries_below_1e-12_max": [int((x < 1e-12 * x.max()).sum()) for x in sd],
                             "S_entries_below_1e-14_max": [int((x < 1e-14 * x.max()).sum()) for x in sd],
                             "blocks_cleaned": len(RAT),
                             "below_threshold_zeroed": int((r < 1e-14).sum()),
                             "within_10x_of_threshold": int(((r >= 1e-15) & (r < 1e-13)).sum()),
                             "within_2x_of_threshold": int(((r >= 5e-15) & (r < 2e-14)).sum()),
                             "kept_between_1e-14_and_1e-12": int(((r >= 1e-14) & (r < 1e-12)).sum())}
        print(act, res["cands"][act], flush=True)
    pathlib.Path(out, "g09f_C7_diag_clean.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
