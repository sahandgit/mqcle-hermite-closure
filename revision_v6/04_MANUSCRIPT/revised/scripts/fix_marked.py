"""Post-process the latexdiff output so that REVTeX tables compile.

latexdiff redefines its FL markers as robust commands (to switch
\\includegraphics), so a marker in front of \\multicolumn breaks the
alignment.  The markers are switches without arguments and no graphics occur
inside tables, so the ones (and any comment lines between them) that directly
precede \\multicolumn are removed.
"""
import re, sys
p = sys.argv[1]
s = open(p, encoding='utf8').read()
pat = re.compile(r'(?:\\DIF(?:add|del)(?:begin|end)FL\s*(?:%[^\n]*\n\s*)*)+(?=\\(?:multicolumn|cline|hline|colrule|toprule|midrule|bottomrule|noalign))')
s, n = pat.subn('', s)
open(p, 'w', encoding='utf8').write(s)
print(f'fix_marked: removed {n} marker runs before \\multicolumn')
