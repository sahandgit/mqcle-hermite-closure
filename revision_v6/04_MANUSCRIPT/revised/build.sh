#!/usr/bin/env bash
# Build the revised manuscript and SI (XeLaTeX, REVTeX 4-2), and optionally the latexdiff marked copy.
#   ./build.sh          main + SI
#   ./build.sh diff     main + SI + marked copy of the main text against the submitted version
# The submitted sources live in ../submitted_src and are never modified.
set -euo pipefail
cd "$(dirname "$0")"
run() { latexmk -xelatex -interaction=nonstopmode -halt-on-error "$1" > "build_${1%.tex}.out" 2>&1 \
        || { echo "BUILD FAILED: $1 (see build_${1%.tex}.out)"; tail -30 "build_${1%.tex}.out"; exit 1; }; }
# main and SI refer to each other through xr: build each twice, the letter last
run mqcle_hermite_closure.tex
run supplementary_material.tex
run mqcle_hermite_closure.tex
run supplementary_material.tex
run response_letter.tex
python3 - <<'EOF'
from pypdf import PdfReader
for f in ("mqcle_hermite_closure.pdf", "supplementary_material.pdf", "response_letter.pdf"):
    print(f"{f}: {len(PdfReader(f).pages)} pages")
EOF
for f in mqcle_hermite_closure supplementary_material response_letter; do
  grep -E "undefined|multiply defined|Overfull \\\\hbox \([0-9]{2,}" "$f.log" | sed "s/^/$f: /" | head -20 || true
done
if [[ "${1:-}" == "diff" ]]; then
  mkdir -p diff
  sed 's#{\.\./results/figures/#{figures/#g' ../submitted_src/mqcle_hermite_closure.tex > diff/old_main.tex
  python3 scripts/flatten_main.py mqcle_hermite_closure.tex diff/new_main_flat.tex
  latexdiff --encoding=utf8 --type=CFONT --math-markup=coarse --exclude-textcmd="section,subsection,subsubsection" diff/old_main.tex diff/new_main_flat.tex > mqcle_hermite_closure_marked.tex 2> diff/latexdiff.err
  python3 scripts/fix_marked.py mqcle_hermite_closure_marked.tex
  python3 scripts/old_labels.py mqcle_hermite_closure_marked.tex
  # REVTeX upper-cases section titles; marking inside them makes XeLaTeX loop, hence --exclude-textcmd and a time limit
  timeout 900 latexmk -xelatex -interaction=nonstopmode -halt-on-error mqcle_hermite_closure_marked.tex > build_marked.out 2>&1 \
    || { echo "MARKED BUILD FAILED (see build_marked.out)"; tail -20 build_marked.out; exit 1; }
  echo "marked copy: mqcle_hermite_closure_marked.pdf"
fi
