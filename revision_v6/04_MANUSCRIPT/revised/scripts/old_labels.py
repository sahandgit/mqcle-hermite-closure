"""Give references in deleted (red) text of the marked copy the numbers they
had in the submitted manuscript.

Builds the submitted main text once (figures stubbed, existing .bbl) to obtain
its .aux, then defines, just before \\begin{document} of the marked copy, every
label that the marked copy references but no longer defines.  The submitted
sources are only copied, never modified."""
import os, re, shutil, subprocess, sys
marked = sys.argv[1]
sub = '../submitted_src'
wd = 'diff/oldbuild'
os.makedirs(wd, exist_ok=True)
for f in ('mqcle_hermite_closure.tex', 'paper_values.tex', 'references.bib', 'mqcle_hermite_closure.bbl'):
    shutil.copy(os.path.join(sub, f), wd)
s = open(os.path.join(wd, 'mqcle_hermite_closure.tex'), encoding='utf8').read()
s = s.replace('\\begin{document}', '\\AtBeginDocument{\\renewcommand{\\includegraphics}[2][]{\\fbox{fig}}}\n\\begin{document}', 1)
open(os.path.join(wd, 'old.tex'), 'w', encoding='utf8').write(s)
shutil.copy(os.path.join(wd, 'mqcle_hermite_closure.bbl'), os.path.join(wd, 'old.bbl'))
for _ in range(2):
    subprocess.run(['xelatex', '-interaction=nonstopmode', 'old.tex'], cwd=wd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
old = {}
for line in open(os.path.join(wd, 'old.aux'), encoding='utf8'):
    m = re.match(r'\\newlabel\{([^}]+)\}(.*)$', line.strip())
    if m: old[m.group(1)] = line.strip()
t = open(marked, encoding='utf8').read()
refs = set(re.findall(r'\\(?:ref|eqref|pageref)\{([^}]+)\}', t))
live = re.sub(r'(?<!\\)%[^\n]*', '', t)          # labels in comments (deleted floats) do not count
defined = set(re.findall(r'\\label\{([^}]+)\}', live))
# labels defined in \input'ed files of the revised text
for f in re.findall(r'\\input\{([^}]+)\}', t):
    fn = f if f.endswith('.tex') else f + '.tex'
    if os.path.exists(fn):
        defined |= set(re.findall(r'\\label\{([^}]+)\}', open(fn, encoding='utf8').read()))
missing = sorted(r for r in refs - defined if not r.startswith(('S-', 'M-')))
lines = [old[r] for r in missing if r in old]
block = '% labels of the submitted manuscript referenced only in deleted text\n' + '\n'.join(lines) + '\n'
assert '\\begin{document}' in t
t = t.replace('\\begin{document}', block + '\\begin{document}', 1)
open(marked, 'w', encoding='utf8').write(t)
print(f'old_labels: defined {len(lines)} old labels; still missing: {[r for r in missing if r not in old]}')
