"""Portable launcher for the archived REV4 numerical kernels.

Only the configuration path and output location are supplied here. The
original kernels, seeds, node counts and observable time lists are retained.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REV = HERE.parent
CODE = REV/'08_CODE'
sys.path.insert(0, str(CODE))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize(name, config):
    module = importlib.import_module(name)
    module.CFG = config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('dense', 'conditional'))
    parser.add_argument('--config', type=Path, default=REV/'configs/g13ci_v1.yaml')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    if a.workers < 1:
        parser.error('--workers must be positive')
    config = a.config.resolve()
    name = 'rev4_ci_dense' if a.study == 'dense' else 'rev4_ci_cond'
    module = importlib.import_module(name)
    module.CFG = str(config)
    out = (a.out or HERE/'outputs'/('rev4_'+a.study+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))).resolve()
    for protected in (REV/'13_PIPELINE_RESULTS', REV/'04_MANUSCRIPT', REV.parent/'results'):
        if out == protected or out.is_relative_to(protected):
            raise ValueError('Use a fresh output directory outside archived inputs')
    if a.study == 'dense':
        jobs = [(kind, b, str(out)) for kind, n in (('PF', 10), ('PQ', 40)) for b in range(n)]
        function = module.unit
    else:
        jobs = [(b, i, k, str(out)) for b in range(6) for i in range(4) for k in range(4)]
        function = module.line
    record = {'study': a.study, 'config_sha256': sha(config), 'driver_sha256': sha(CODE/(name+'.py')),
              'launcher_sha256': sha(Path(__file__)), 'unit_count': len(jobs),
              'times': {'PF': module.T_PF, 'PQ': module.T_PQ} if a.study == 'dense' else module.T}
    if a.plan_only:
        print(json.dumps({**record, 'configuration': str(config), 'output': str(out), 'workers': a.workers}, indent=2))
        return
    marker = out/'portable_run_meta.json'
    if out.exists():
        if not a.resume or not marker.exists() or json.loads(marker.read_text()) != record:
            raise ValueError('Existing output requires --resume and identical source/configuration')
    else:
        out.mkdir(parents=True)
        marker.write_text(json.dumps(record, indent=2))
    with mp.Pool(a.workers, initializer=initialize, initargs=(name, str(config))) as pool:
        for filename, seconds in pool.imap_unordered(function, jobs):
            print(Path(filename).name, f'{seconds:.1f} s', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
