"""Inline the \\input{sections_s2/...} files of the main text (only those), so
that latexdiff can compare the revised text with the submitted single-file
source without flattening the bibliography."""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf8').read()
def inline(m):
    return open(m.group(1) + '.tex', encoding='utf8').read()
s, n = re.subn(r'\\input\{(sections_s2/[^}]+)\}', inline, s)
open(dst, 'w', encoding='utf8').write(s)
print(f'flatten_main: inlined {n} section files')
