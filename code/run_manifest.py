"""
Added in v1.22: records how a full run was made, so that a reader can tell what was rebuilt and from what.

Writes docs/run_manifest_v1.36.json: the commit, the commands, the processor and the matrix routines (OpenBLAS kernels) actually in
use, the versions of Python and of the packages in requirements.txt, the fixed random seeds, and SHA-256 checksums of every input
file (data/, the stored GPU forecasts in results/colab_raw/ and results/deep_refits/, the numbers of the Apple computer, the notebook, and the
downloads and stored results of the two U.S. tests) and of every result and figure. Since v1.27 it also holds the checksum of the content of every
compressed file (the bytes of such a file change with the time stamp inside it, the content does not) and names the outputs that are rebuilt
by the run but not stored in the repository. python code/check_manifest.py compares a copy of the repository with the record by both.
Usage, from the repository root after bash run_all.sh:  python code/run_manifest.py [minutes the run took] [a note on the run]
"""
import datetime
import gzip
import hashlib
import json
import lzma
import os
import platform
import re
import subprocess
import sys
from importlib import metadata

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def sha(path, content=False):
    """SHA-256 of a file, or with content=True of what a .gz or .xz file holds."""
    h = hashlib.sha256()
    with (gzip.open if content and path.endswith('.gz') else lzma.open if content and path.endswith('.xz') else open)(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tree(folder, skip=()):
    out = {}
    for d, _, files in sorted(os.walk(os.path.join(ROOT, folder))):
        for f in sorted(files):
            p = os.path.relpath(os.path.join(d, f), ROOT)
            if not any(p.startswith(s) for s in skip) and '__pycache__' not in p:
                out[p] = sha(os.path.join(ROOT, p))
    return out


def git(*args):
    r = subprocess.run(['git', '-C', ROOT, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def blas():
    import numpy  # noqa: F401  (loads OpenBLAS)
    try:
        from threadpoolctl import threadpool_info
        return [{k: i.get(k) for k in ('internal_api', 'version', 'architecture', 'num_threads')} for i in threadpool_info()]
    except ImportError:
        return 'threadpoolctl not installed'


def seeds():
    """Fixed seeds as they appear in the scripts (default_rng, seed=, random_state=)."""
    out = {}
    for f in sorted(os.listdir(os.path.join(ROOT, 'code'))):
        if f.endswith('.py'):
            t = open(os.path.join(ROOT, 'code', f), encoding='utf-8').read()
            v = sorted({int(x) for x in re.findall(r'(?:default_rng\(|seed\s*=\s*|SEED\s*=\s*|random_state\s*=\s*|RandomState\()(\d+)', t)})
            if v:
                out[f] = v
    return out


US = ('external_us/results/us_extra.json', 'external_us/results/us_edge.json', 'external_us/results/us_edge_rows.csv.gz',
      'external_us/results/check_us_from_ensemble.json', 'external_us/results/us_years.csv', 'external_us/results/us_years.json', 'external_us/results/us_gross_net.json',
      'external_us/results/us_burden.json', 'external_us/results/us_carry.json', 'external_us/results/us_utility.json', 'external_us/results/us_utility_sales.csv.gz',
      'external_us/results/us_split.json', 'external_us/results/us_split_sales.csv.gz', 'external_us/results/us_orders.json', 'external_us/results/us_orders_sales.csv.gz',
      'external_us/results/evidence_trail.json')   # rebuilt by run_all.sh from the stored results of the U.S. test (v1.26 to v1.35)
US2 = ('external_us2/results/compare.json', 'external_us2/results/check2_from_average.json')                       # the same for the second U.S. test (v1.36)

if __name__ == '__main__':
    cpu = next((line.split(':')[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name')), None) if os.path.exists('/proc/cpuinfo') else platform.processor()
    flags = open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else ''
    pk = [re.split(r'[=<>~ ]', line.strip())[0] for f in ('requirements.txt', 'requirements-tests.txt') for line in open(os.path.join(ROOT, f)) if line.strip() and not line.startswith('#')]
    M = dict(written=datetime.date.today().isoformat(), commit=git('rev-parse', 'HEAD'), uncommitted_changes=bool(git('status', '--porcelain', '--', 'code', 'data', 'run_all.sh')),
             commands=['OPENBLAS_CORETYPE=SkylakeX bash run_all.sh', 'python code/run_manifest.py'], minutes=float(sys.argv[1]) if len(sys.argv) > 1 else None, note=sys.argv[2] if len(sys.argv) > 2 else None,
             python=platform.python_version(), system=platform.platform(), cpu=cpu, cores=os.cpu_count(), avx512=' avx512f' in flags, openblas_coretype=os.environ.get('OPENBLAS_CORETYPE'), blas=blas(),
             packages={p: metadata.version(p) for p in pk}, seeds=seeds(),
             recomputed='every file in results/ and figures/ except the stored GPU forecasts in results/colab_raw/ (DeepAR, temporal fusion transformer, Chronos-Bolt, Chronos-2, TimesFM 2.5) and in results/deep_refits/ (15 new trainings of the first two), the registration files results/prospective_*_registration.json, the archives of earlier drafts, the computing time in results/screen_timing.json, which is measured once, and the stored refits of the two networks in results/network_row_refits.csv.gz (code/unit_check_networks.py --train). The two registered U.S. tests are not run again (external_us/run_us.sh, external_us2/run_us2.sh); only their descriptive additions and their second programs are, from the stored files',
             inputs={**tree('data'), **tree('results/colab_raw'), **tree('results/deep_refits'), **tree('docs/rerun_apple_m1', ('docs/rerun_apple_m1/differences.csv', 'docs/rerun_apple_m1/README.md')), **tree('colab'), **tree('external_us/data'), **tree('external_us/results', US), **tree('external_us2/data'), **tree('external_us2/results', US2 + ('external_us2/results/parts', 'external_us2/results/us_forecasts'))},
             outputs={**tree('results', ('results/colab_raw', 'results/deep_refits/', 'results/archive_')), **tree('figures'), **{p: sha(os.path.join(ROOT, p)) for p in US + US2}})
    files = {**M['inputs'], **M['outputs']}; stored = set((git('ls-files') or '').split('\n'))
    M['contents'] = {p: sha(os.path.join(ROOT, p), True) for p in files if p.endswith(('.gz', '.xz'))}
    M['rebuilt but not stored in the repository'] = sorted(p for p in M['outputs'] if p not in stored) if len(stored) > 1 else None
    json.dump(M, open(os.path.join(ROOT, 'docs', 'run_manifest_v1.36.json'), 'w'), indent=1)
    print(len(M['inputs']), 'inputs,', len(M['outputs']), 'outputs; commit', M['commit'], '; kernels', M['blas'])
