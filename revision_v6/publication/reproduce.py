"""Portable, non-destructive replay of the revised paper's saved evidence.

The original calculation and figure scripts remain byte-identical. Outputs
are redirected to a separate directory; no production experiment is launched.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / 'revision_v6'
HERE = Path(__file__).resolve().parent
SCRIPTS = REV / '04_MANUSCRIPT/revised/scripts'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def verify():
    manifest = json.loads((HERE/'MANIFEST.json').read_text(encoding='utf-8'))
    bad = []
    for i, (rel, expected) in enumerate(manifest['files'].items(), 1):
        p = (ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p) != expected:
            bad.append(rel)
        if i % 500 == 0:
            print('Verified', i, '/', len(manifest['files']), flush=True)
    if bad:
        raise ValueError('Missing/changed publication files; run git lfs pull first if needed: '+str(bad[:20]))
    print('PASS:', len(manifest['files']), 'publication code/data files match SHA-256.', flush=True)
    return manifest


def literal_inputs(path):
    values = []
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('INPUTS', 'CI_FILES') for t in node.targets):
            data = ast.literal_eval(node.value)
            if path.name == 'rev_values.py':
                values.extend(v[0] for v in data.values())
            else:
                values.extend(data)
    return values


def copy_once(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError('Existing replay input differs: '+str(target))
        return
    shutil.copyfile(source, target)


def evidence(directory):
    """Materialize the historical cloud evidence layout from published paths."""
    directory.mkdir(parents=True, exist_ok=True)
    rels = set()
    for name in ('rev_values.py', 'fig_method.py', 'fig_ci_model.py', 'fig_ci_horizon.py'):
        rels.update(literal_inputs(SCRIPTS/name))
    for rel in sorted(rels):
        source = REV/'13_PIPELINE_RESULTS'/rel
        if rel.startswith('configs/'):
            source = REV/rel
        if not source.is_file():
            raise FileNotFoundError(source)
        copy_once(source, directory/rel)
    # The conditional-line replay uses the original registered A6 units.
    for source in (REV/'13_PIPELINE_RESULTS/G13_2DCI_A6/units').glob('*'):
        if source.is_file() and source.suffix in ('.npz', '.json'):
            copy_once(source, directory/'G13_2DCI_A6/units'/source.name)
    for source in (REV/'27_TULLY_DAC_ALL_METHODS').rglob('*'):
        if source.is_file():
            copy_once(source, directory/'27_TULLY_DAC_ALL_METHODS'/source.relative_to(REV/'27_TULLY_DAC_ALL_METHODS'))
    for p in (10, 20, 30, 40, 70, 100):
        source = ROOT/f'results/raw/11_pbme_projected_P{p}.json'
        copy_once(source, directory/'results_raw'/source.name)
    return directory


def command(script, *args):
    print('Running', script, flush=True)
    subprocess.run([sys.executable, '-B', str(SCRIPTS/script), *map(str, args)], cwd=ROOT, check=True)


def tully_figures(out):
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SCRIPTS))
    original_argv = sys.argv[:]
    try:
        spec = importlib.util.spec_from_file_location('revised_tully', SCRIPTS/'fig_tully_stage2.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.OUT = out
        module.pf.FIG = out
        module.ftr.OUT = out
        rep = module.ftr._check_reproduction()
        info = {'fig2': module.fig2_s2(), 'populations': module.fig_pop_s2()}
        module.fig_coh_s2()
        module.fig_leak_s2()
        result = {'reproduction_check_P10_d050_vs_archive': {k: float(v) for k, v in rep.items()},
                  'info': info, 'inputs_sha256': module.ftr.prov}
        (out/'fig_tully_stage3.provenance.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    finally:
        sys.argv[:] = original_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'prepare', 'values', 'figures', 'all'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    verify()
    if args.action == 'verify':
        return
    out = args.out or HERE/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = out.resolve()
    # Prevent redirection into the archived evidence or manuscript workspace.
    for protected in (REV/'13_PIPELINE_RESULTS', REV/'04_MANUSCRIPT', ROOT/'results', ROOT/'src'):
        if out == protected or out.is_relative_to(protected):
            raise ValueError('Replay outputs must be separate from historical inputs: '+str(out))
    out.mkdir(parents=True, exist_ok=False)
    ev = evidence(out/'evidence')
    if args.action in ('values', 'all'):
        values = out/'values'; values.mkdir(); (values/'tables').mkdir()
        copy_once(HERE/'inputs/paper_values.tex', values/'paper_values.tex')
        command('rev_values.py', '--evidence', ev, '--out', values)
        actual = json.loads((values/'paper_values_rev.json').read_text())['macros']
        expected = json.loads((REV/'04_MANUSCRIPT/revised/paper_values_rev.json').read_text())['macros']
        actual = {k: v['value'] for k, v in actual.items()}
        expected = {k: v['value'] for k, v in expected.items()}
        if actual != expected:
            raise ValueError('Recomputed numerical macros differ from the revised saved values')
        print('PASS:', len(actual), 'numerical macros reproduced exactly.', flush=True)
    if args.action in ('figures', 'all'):
        figs = out/'figures'; figs.mkdir()
        for script in ('fig_method.py', 'fig_ci_model.py', 'fig_ci_horizon.py'):
            command(script, '--evidence', ev, '--out', figs)
        tully_figures(figs)
    print('Replay outputs:', out, flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
