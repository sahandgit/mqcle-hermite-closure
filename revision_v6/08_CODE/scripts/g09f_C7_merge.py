#!/usr/bin/env python3
"""Merge the parts of a C7 run that was split to respect the 120 s per-experiment limit (reads JSON only).

  audit: parts hold disjoint subsets of the theta keys of one force -> {"force", "theta": union}
  list : parts hold contiguous blocks of one case list (cases --part, useful --cases) -> concatenation in input order
The merged file has the name and structure the unsplit run writes, so downstream runs consume it unchanged.
Usage: g09f_C7_merge.py OUTDIR {audit|list} OUTNAME PART_JSON [PART_JSON ...]
"""
import json
import pathlib
import sys


def main():
    out, kind, name, parts = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    docs = [json.loads(pathlib.Path(p).read_text()) for p in parts]
    if kind == "audit":
        forces = {d["force"] for d in docs}
        assert len(forces) == 1, f"parts belong to different forces: {forces}"
        keys = [k for d in docs for k in d["theta"]]
        assert len(keys) == len(set(keys)), f"overlapping theta keys: {keys}"
        merged = {"force": docs[0]["force"], "theta": {k: v for d in docs for k, v in d["theta"].items()}}
        desc = f"force {docs[0]['force']}, theta {keys}"
    elif kind == "list":
        merged = [r for d in docs for r in d]
        names = [r["case"]["name"] for r in merged]
        assert len(names) == len(set(names)), f"duplicate cases: {names}"
        desc = f"{len(merged)} records: {names}"
    else:
        raise SystemExit(f"unknown kind {kind}")
    pathlib.Path(out, name).write_text(json.dumps(merged, indent=1, default=float))
    print(f"merged {len(parts)} parts into {name}: {desc}")


if __name__ == "__main__":
    main()
