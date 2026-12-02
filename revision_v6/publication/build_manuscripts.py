"""Build the frozen revised manuscript in a fresh, separate directory.

Requires the manuscript Python requirements and a TeX installation with
latexmk, XeLaTeX, BibTeX, REVTeX 4-2 and the packages used by the sources.
Archived manuscript sources and PDFs are never overwritten.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANUSCRIPT = ROOT / 'revision_v6/04_MANUSCRIPT'
SOURCE = MANUSCRIPT / 'revised'
NAMES = ('mqcle_hermite_closure', 'supplementary_material',
         'response_letter', 'mqcle_hermite_closure_marked')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    from pypdf import PdfReader
    latexmk = shutil.which('latexmk')
    if not latexmk or not shutil.which('xelatex') or not shutil.which('bibtex'):
        parser.error('Install TeX Live or MiKTeX with latexmk, XeLaTeX and BibTeX on PATH')
    out = (args.out or HERE/'outputs'/datetime.now(timezone.utc).strftime('manuscript_%Y%m%dT%H%M%S%fZ')).resolve()
    for protected in (MANUSCRIPT, ROOT/'results', ROOT/'src',
                      ROOT/'revision_v6/13_PIPELINE_RESULTS', ROOT/'revision_v6/08_CODE'):
        if out == protected or out.is_relative_to(protected):
            parser.error('Choose an output directory outside historical inputs')
    out.mkdir(parents=True, exist_ok=False)
    work = out/'revised'
    # Historical build records remain in Git; fresh builds ignore their caches.
    shutil.copytree(SOURCE, work, ignore=shutil.ignore_patterns(
        'node_modules', '__pycache__', '*.fdb_latexmk', '*.fls', '*.log', '*.blg', '*.out', '*.xdv'))
    shutil.copytree(MANUSCRIPT/'submitted_src', out/'submitted_src')
    env = os.environ.copy()
    creation = PdfReader(SOURCE/(NAMES[0]+'.pdf')).metadata.creation_date
    if creation is not None:
        env['SOURCE_DATE_EPOCH'] = str(int(creation.timestamp()))
        env['FORCE_SOURCE_DATE'] = '1'
    order = (NAMES[0], NAMES[1], NAMES[0], NAMES[1], NAMES[2], NAMES[3])
    for i, name in enumerate(order, 1):
        log = out/f'build_{i}_{name}.txt'
        print(f'Building {name} ({i}/{len(order)})', flush=True)
        with log.open('wb') as stream:
            result = subprocess.run([latexmk, '-g', '-xelatex', '-interaction=nonstopmode',
                                     '-halt-on-error', name+'.tex'], cwd=work,
                                    stdout=stream, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f'Build failed; read {log}')
    report = {'source': 'revision_v6/04_MANUSCRIPT/revised', 'documents': {}}
    for name in NAMES:
        baseline = len(PdfReader(SOURCE/(name+'.pdf')).pages)
        generated = len(PdfReader(work/(name+'.pdf')).pages)
        report['documents'][name] = {'archived_pages': baseline, 'rebuilt_pages': generated}
        log = (work/(name+'.log')).read_text(encoding='latin-1')
        bad = [x for x in ('There were undefined references', 'There were undefined citations',
                           'multiply defined', 'Float too large') if x in log]
        report['documents'][name]['log_flags'] = bad
    (out/'BUILD_VALIDATION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('Build outputs:', out, flush=True)
    if any(v['log_flags'] or v['archived_pages'] != v['rebuilt_pages'] for v in report['documents'].values()):
        raise RuntimeError('Rebuilt page counts or LaTeX diagnostics differ; inspect BUILD_VALIDATION.json')


if __name__ == '__main__':
    main()
