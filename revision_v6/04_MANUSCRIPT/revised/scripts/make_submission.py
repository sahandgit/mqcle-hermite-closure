#!/usr/bin/env python3
"""Assemble the JCP upload set for the revised manuscript (JCP26-AR-04679, first revision).

Run from the `revised` folder after `./build.sh diff`:

    python3 scripts/make_submission.py OUTDIR            (refuses while \\authors{} flags remain in the letter)
    python3 scripts/make_submission.py --draft OUTDIR    (builds anyway, for checking)

OUTDIR receives
  JCP26-AR-04679_R1_response_letter.pdf        -> file type "Response Letter"
  JCP26-AR-04679_R1_manuscript.pdf             -> clean revised manuscript (author-generated PDF)
  JCP26-AR-04679_R1_marked_up_manuscript.pdf   -> file type "Marked Up Manuscript"
  JCP26-AR-04679_R1_supplementary_material.pdf -> file type "Supplementary Material"
  JCP26-AR-04679_R1_alt_text.docx              -> alt text for the figures and tables (Word)
  latex_source/  and  JCP26-AR-04679_R1_latex_source.zip
      one self-contained .tex (sections, value macros and tables inlined; references into the
      supplementary material frozen from supplementary_material.aux; bibliography inlined from
      the .bbl; full-line comments removed) and the figure files it includes, flat.
  SHA256SUMS.txt

The flattened source is compiled with pdfLaTeX and with XeLaTeX in a scratch folder; the script
stops unless both runs finish without errors or undefined references and the extracted text agrees
with the author-built PDF.
"""
import difflib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

MAIN = "mqcle_hermite_closure"
TAG = "JCP26-AR-04679_R1"
COPIES = [
    ("response_letter.pdf", f"{TAG}_response_letter.pdf"),
    (f"{MAIN}.pdf", f"{TAG}_manuscript.pdf"),
    (f"{MAIN}_marked.pdf", f"{TAG}_marked_up_manuscript.pdf"),
    ("supplementary_material.pdf", f"{TAG}_supplementary_material.pdf"),
    ("alt_text_figures_tables.docx", f"{TAG}_alt_text.docx"),
]


def die(msg):
    sys.exit("make_submission: " + msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inline_inputs(text, depth=0):
    """Replace uncommented \\input{file} by the file's contents, recursively."""
    if depth > 5:
        die("\\input nesting too deep")
    out = []
    for line in text.splitlines(keepends=True):
        code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        m = re.search(r"\\input\{([^}]*)\}", code)
        if not m:
            out.append(line)
            continue
        name = m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"
        if not os.path.exists(name):
            die(f"missing input file {name}")
        body = inline_inputs(open(name, encoding="utf-8").read(), depth + 1)
        out.append(code[: m.start()] + "\n" + body.rstrip("\n") + "\n" + code[m.end():].lstrip(" "))
        if not out[-1].endswith("\n"):
            out[-1] += "\n"
    return "".join(out)


def si_labels():
    labels = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}", open("supplementary_material.aux", encoding="utf-8").read()):
        labels[m.group(1)] = m.group(2)
    return labels


def flatten(outdir):
    src = open(f"{MAIN}.tex", encoding="utf-8").read()
    src = inline_inputs(src)
    # cross-references into the supplementary material: freeze to the numbers of the current SI build
    n_xr = src.count("\\externaldocument[S-]{supplementary_material}")
    if n_xr != 1:
        die("expected one \\externaldocument line")
    src = re.sub(r"^\\usepackage\{xr\}\s*\n", "", src, flags=re.M)
    src = re.sub(r"^\\externaldocument\[S-\]\{supplementary_material\}\s*\n", "", src, flags=re.M)
    labels = si_labels()
    missing = set()

    def frozen(m):
        key = m.group(1)
        if key not in labels:
            missing.add(key)
            return m.group(0)
        return labels[key]

    src, n_ref = re.subn(r"\\ref\{S-([^}]*)\}", frozen, src)
    if missing:
        die(f"SI labels not found in supplementary_material.aux: {sorted(missing)}")
    if re.search(r"ref\{S-", src):
        die("an unhandled reference into the SI remains")
    # bibliography: inline the .bbl produced by the author build
    bbl = open(f"{MAIN}.bbl", encoding="utf-8").read()
    if src.count("\\bibliography{references}") != 1:
        die("expected one \\bibliography{references}")
    src = src.replace("\\bibliography{references}", bbl.strip() + "\n")
    # full-line comments
    src = "".join(l for l in src.splitlines(keepends=True) if not re.match(r"^\s*%", l))
    src = re.sub(r"\n{3,}", "\n\n", src)
    # figures: flat file names
    figs = {}

    def flat_fig(m):
        path = m.group(2)
        base = os.path.basename(path)
        if base in figs and figs[base] != path:
            die(f"two figures share the name {base}")
        figs[base] = path
        return m.group(1) + "{" + base + "}"

    src = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]*)\}", flat_fig, src)
    os.makedirs(outdir, exist_ok=True)
    for base, path in figs.items():
        if not os.path.exists(path):
            die(f"missing figure {path}")
        shutil.copy2(path, os.path.join(outdir, base))
    with open(os.path.join(outdir, f"{MAIN}.tex"), "w", encoding="utf-8") as f:
        f.write(src)
    if any(ord(c) > 127 for c in src):
        die("non-ASCII characters in the flattened source")
    print(f"flattened source: {len(src.splitlines())} lines, {n_ref} SI references frozen, "
          f"{len(figs)} figure files, bibliography inlined")
    return sorted(figs)


def text_of(pdf):
    """Extracted text with whitespace, end-of-line hyphens and f-ligatures removed (pdfLaTeX and
    XeLaTeX encode ligatures differently, so they are dropped from both sides)."""
    t = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True, check=True).stdout
    t = re.sub(r"-\n", "", t)
    t = re.sub(r"\s+", "", t)
    for lig in ("\ufb03", "\ufb04", "\ufb00", "\ufb01", "\ufb02", "ffi", "ffl", "ff", "fi", "fl"):
        t = t.replace(lig, "")
    return t


def test_compile(srcdir, reference_pdf):
    for engine in ("pdflatex", "xelatex"):
        with tempfile.TemporaryDirectory() as tmp:
            for name in os.listdir(srcdir):
                shutil.copy2(os.path.join(srcdir, name), tmp)
            for _ in range(3):
                r = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", f"{MAIN}.tex"],
                                   cwd=tmp, capture_output=True, text=True)
                if r.returncode != 0:
                    die(f"{engine} failed:\n" + r.stdout[-2000:])
            log = open(os.path.join(tmp, f"{MAIN}.log"), encoding="latin-1").read()
            bad = re.findall(r"(?:Reference|Citation) `[^']*' on page \d+ undefined", log)
            if bad or "multiply defined" in log:
                die(f"{engine}: undefined or multiply defined references: {bad[:5]}")
            pdf = os.path.join(tmp, f"{MAIN}.pdf")
            pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
            ref_pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", reference_pdf], capture_output=True, text=True).stdout).group(1))
            a, b = text_of(reference_pdf), text_of(pdf)
            if engine == "xelatex":
                # same engine as the author PDF: the flattened source must reproduce its text exactly
                ok = a == b
                print(f"{engine}: {pages} pages (author PDF {ref_pages}), text identical: {ok}")
            else:
                # pdfLaTeX orders some glyphs of displayed mathematics differently in the extracted text;
                # compare sentence by sentence
                sa, sb = a.split("."), b.split(".")
                ratio = difflib.SequenceMatcher(None, sa, sb, autojunk=False).ratio()
                ok = ratio > 0.9
                print(f"{engine}: {pages} pages (author PDF {ref_pages}), sentence-level agreement {ratio:.4f}")
            if pages != ref_pages or not ok:
                die(f"{engine}: output differs from the author-built PDF")


def plain(tex):
    """LaTeX title/abstract text to plain Unicode for the web form."""
    t = " ".join(tex.split())
    t = t.replace("---", "\u2014").replace("--", "\u2013").replace("~", " ").replace("\\,", " ")
    t = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", t)
    if re.search(r"[\\{}$]", t):
        die("title or abstract contains LaTeX that the plain-text conversion does not handle: " + t[:80])
    return t


def main():
    args = [a for a in sys.argv[1:] if a != "--draft"]
    draft = "--draft" in sys.argv[1:]
    if len(args) != 1:
        die("usage: python3 scripts/make_submission.py [--draft] OUTDIR")
    out = os.path.abspath(args[0])
    flags = [l.strip() for l in open("response_letter.tex", encoding="utf-8") if re.match(r"^[^%]*\\authors\{", l)]
    if flags and not draft:
        die(f"{len(flags)} \\authors{{}} flag(s) remain in response_letter.tex; resolve them or pass --draft")
    if os.path.exists(out) and os.listdir(out):
        die(f"{out} exists and is not empty")
    os.makedirs(out, exist_ok=True)
    for src, _ in COPIES:
        if not os.path.exists(src):
            die(f"missing {src}; run ./build.sh diff first")
        if src.endswith(".pdf"):
            # every local file the build read (from latexmk's .fls) must be older than the PDF
            fls = src[:-4] + ".fls"
            if not os.path.exists(fls):
                die(f"missing {fls}")
            here = os.getcwd()
            inputs = set()
            for line in open(fls, encoding="utf-8", errors="ignore"):
                if line.startswith("INPUT "):
                    f = os.path.normpath(os.path.join(here, line[6:].strip()))
                    if f.startswith(here + os.sep) and not f.endswith((".aux", ".out", ".bbl", ".toc")) and os.path.exists(f):
                        inputs.add(f)
            stale = [os.path.relpath(f) for f in inputs if os.path.getmtime(f) > os.path.getmtime(src)]
            if stale:
                die(f"{src} is older than {stale[:3]}; run ./build.sh diff first")
    for src, dst in COPIES:
        shutil.copy2(src, os.path.join(out, dst))
    tex = open(f"{MAIN}.tex", encoding="utf-8").read()
    title = plain(re.search(r"\\title\{(.*?)\}\s*\n", tex, flags=re.S).group(1))
    abstract = plain(tex[tex.index("\\begin{abstract}") + len("\\begin{abstract}"):tex.index("\\end{abstract}")])
    with open(os.path.join(out, f"{TAG}_title_abstract_for_form.txt"), "w", encoding="utf-8") as f:
        f.write(f"Title:\n{title}\n\nAbstract ({len(abstract.split())} words):\n{abstract}\n")
    srcdir = os.path.join(out, "latex_source")
    flatten(srcdir)
    test_compile(srcdir, f"{MAIN}.pdf")
    with zipfile.ZipFile(os.path.join(out, f"{TAG}_latex_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(srcdir)):
            z.write(os.path.join(srcdir, name), name)
    for root, _, files in os.walk(out):
        for name in files:
            os.chmod(os.path.join(root, name), 0o644)
    with open(os.path.join(out, "SHA256SUMS.txt"), "w") as f:
        for root, _, files in sorted(os.walk(out)):
            for name in sorted(files):
                if name == "SHA256SUMS.txt":
                    continue
                p = os.path.join(root, name)
                f.write(f"{sha256(p)}  {os.path.relpath(p, out)}\n")
    print(f"upload set written to {out}")


if __name__ == "__main__":
    main()
