"""Assemble stage-2 section sources: replace <<EQ:label>> and <<FIG:label>> placeholders by the exact LaTeX blocks of the
stage-1 main text (mqcle_hermite_closure_stage1.tex), so that no equation or figure body is retyped.
Usage: python3 scripts/assemble_s2.py sections_s2/x.src [...]   ->  sections_s2/x.tex
"""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "mqcle_hermite_closure_stage1.tex").read_text()


def block(label, env_names):
    i = SRC.find("\\label{" + label + "}")
    if i < 0:
        sys.exit(f"label not found: {label}")
    starts = [(SRC.rfind("\\begin{" + e + "}", 0, i), e) for e in env_names]
    s, env = max(starts)
    if s < 0:
        sys.exit(f"no environment around {label}")
    e = SRC.find("\\end{" + env + "}", i) + len("\\end{" + env + "}")
    return SRC[s:e]


for f in sys.argv[1:]:
    p = Path(f); text = p.read_text()
    text = re.sub(r"<<EQ:([^>]+)>>", lambda m: block(m.group(1), ("equation", "equation*")), text)
    text = re.sub(r"<<FIG:([^>]+)>>", lambda m: block(m.group(1), ("figure*", "figure")), text)
    text = re.sub(r"<<TAB:([^>]+)>>", lambda m: block(m.group(1), ("table*", "table")), text)
    # references to sections of the supplementary material go through xr (labels sec:S1 ... sec:S12)
    text = re.sub(r"Secs\.~S(\d+) and S(\d+)", r"Secs.~\\ref{S-sec:S\1} and \\ref{S-sec:S\2}", text)
    text = re.sub(r"Sec\.~S(\d+)\b", r"Sec.~\\ref{S-sec:S\1}", text)
    if "<<" in text:
        sys.exit(f"unresolved placeholder in {f}")
    p.with_suffix(".tex").write_text(text)
    print("wrote", p.with_suffix(".tex").name, len(text))
