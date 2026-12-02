#!/usr/bin/env python3
"""Diagnostic: per-nnz matvec time of the coarse operator L0 versus refined candidates La (C7 Task 6 anomaly).

In g09f_C7_useful.json the coarse matvec was slower than candidate matvecs with more nonzeros (B07: 1.84 ms vs
~1.3 ms).  This script reports sparse-format properties and interleaved timings for L0 (cached assembly, as used),
L0 rebuilt from a fresh assembly, L0 canonicalized (sorted indices, int32), and the four candidates of one case.
Usage: g09f_C7_diag_matvec.py OUTDIR CASE_NAME
"""
import json
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C7 as C7  # noqa: E402


def props(A):
    A = A if sp.isspmatrix_csr(A) or isinstance(A, sp.csr_array) else A.tocsr()
    return {"format": A.format, "shape": list(A.shape), "nnz": int(A.nnz), "explicit_zeros": int(np.sum(A.data == 0)),
            "sorted": bool(A.has_sorted_indices), "canonical": bool(A.has_canonical_format),
            "indices_dtype": str(A.indices.dtype), "data_dtype": str(A.data.dtype), "nnz_per_row": A.nnz / A.shape[0]}


def main():
    out, name = sys.argv[1], sys.argv[2]
    case = C7.find_case(name)
    M = C7.meshes(20, 4)
    F, a = np.asarray(case["F"], float), np.asarray(case["a"], float)
    G = C7.force_G(F, a)
    ops = {"L0_cached": C7.force_op(M["S0"], G), "L0_fresh": C7.force_op(C7.assemble(M["m0"]), G)}
    L0c = ops["L0_cached"].tocsr(copy=True)
    L0c.sum_duplicates()
    L0c.sort_indices()
    L0c.eliminate_zeros()
    ops["L0_canonical"] = L0c
    rec = C7.evaluate(case)
    for act, tup in C7.ACT.items():
        ma = M["m0"].refine({k: tup for k in rec["flagged_cells"]})
        ops["La_" + act] = C7.force_op(C7.assemble(ma), G)
    rng = np.random.default_rng(0)
    xs = {k: rng.standard_normal(A.shape[1]) for k, A in ops.items()}
    t = {k: [] for k in ops}
    for _ in range(25):                                   # interleaved round-robin
        for k, A in ops.items():
            x = xs[k]
            t0 = time.perf_counter()
            for _ in range(4):
                A @ x
            t[k].append((time.perf_counter() - t0) / 4)
    res = {k: {**props(ops[k]), "t_median_ms": 1e3 * float(np.median(t[k])), "t_q10_ms": 1e3 * float(np.quantile(t[k], 0.1)),
               "ns_per_nnz": 1e9 * float(np.median(t[k])) / ops[k].nnz} for k in ops}
    res["_case"] = name
    res["_type_L0_cached"] = type(ops["L0_cached"]).__name__
    pathlib.Path(out, "g09f_C7_diag_matvec.json").write_text(json.dumps(res, indent=1))
    for k in ops:
        r = res[k]
        print("%-14s nnz %9d zeros %6d sorted %-5s canon %-5s idx %-5s t %.3f ms (q10 %.3f) %.3f ns/nnz" % (
            k, r["nnz"], r["explicit_zeros"], r["sorted"], r["canonical"], r["indices_dtype"], r["t_median_ms"], r["t_q10_ms"], r["ns_per_nnz"]))


if __name__ == "__main__":
    main()
