"""
Compare the results of a finished run (bash run_all.sh) on another computer with the results stored in the repository
(added in v1.23; defined in docs/analysis_spec_v1.23.md, part 2, before such a run was made).

The stored results are read from git (the commit that is checked out), so the folder must be a git clone.
Outputs: results/rerun_report.json and the same as text on the screen; since v1.25 also results/rerun_differences_by_field.csv, every number
that is not identical, and the p-values that lie on the other side of 0.05. Lists sorted by a score are compared model by model.
Usage  : python code/compare_run.py
"""
import csv
import gzip
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import rerun_differences as RD
from paths import RESULTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ['way', 'unique_id', 'season']
WAYS = {'median': 'median alone', 'raw': 'distribution as issued', 'recal': 'recalibrated distribution', 'pr': 'median and all past errors', 'pr36': 'median and recent errors', 'mean': 'mean alone'}
H1, CE = '/key_secondary/h1_check/H1 literal (mean realised V over markets)', '/key_secondary/h1_check/H1 as run (CE over markets within season)'
H6, PAIR = '/key_secondary/family/H6: CE(M5) - CE(SARIMA), prob, gamma 2, rule B', '/risk_pair/pr36 - recal/mean'
MAIN = [                                                                     # (what, path of the value, paths of its interval, decimals)
    ('Distribution minus median, points (H1)', H1 + '/estimate', (H1 + '/ci90_signflip_lo', H1 + '/ci90_signflip_hi'), 2),
    ('The same as certainty equivalent', CE + '/estimate', (CE + '/ci90_signflip_lo', CE + '/ci90_signflip_hi'), 2),
    ('Same sale month as the median, of 60', '/risk_information/rules/B/recal/same_month', None, 0),
    ('Recent errors minus distribution, points', PAIR + '/mean', (PAIR + '/ci90/0', PAIR + '/ci90/1'), 2),
    ('Same sale month in both, of 60', '/risk_pair/pr36 - recal/timing/same', None, 0),
    ('Score of the median', '/risk_scores/scores/median/quantile score, all', None, 4),
    ('Score of the recalibrated distribution', '/risk_scores/scores/recal/quantile score, all', None, 4),
    ('Score of the median with recent errors', '/risk_scores/scores/pr36/quantile score, all', None, 4),
    ('M5 minus SARIMA, points (H6)', H6 + '/estimate', (H6 + '/ci90_lo', H6 + '/ci90_hi'), 2),
]


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, check=True).stdout


def leaves(x, p=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f'{p}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f'{p}/{i}')
    else:
        yield p, x


def table(b):
    return pd.read_csv(io.BytesIO(gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b))


def below_cost(rows, audit):
    own = rows.assign(f=rows.V_SF < rows.b - 1e-12).groupby('way').f.sum()
    a = audit[(audit.setting == 'main') & (audit.fallback == 'median')]; shared = a.groupby('way').below.sum()
    return {w: [int(own[w]), int(shared[w])] for w in ('median', 'recal', 'pr36')}


def computer():
    import scipy
    import statsmodels
    blas = np.show_config(mode='dicts').get('Build Dependencies', {}).get('blas', {})
    cpu = platform.processor()
    if sys.platform == 'darwin':
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip() or cpu
    elif os.path.exists('/proc/cpuinfo'):
        cpu = next((x.split(':')[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')), cpu)
    return dict(system=platform.platform(), processor=cpu, machine=platform.machine(), threads=os.cpu_count(), python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                statsmodels=statsmodels.__version__, matrix_routines=f"{blas.get('name')} {blas.get('version')}", openblas_coretype=os.environ.get('OPENBLAS_CORETYPE'))


def main():
    head = git('rev-parse', 'HEAD').decode().strip(); path = lambda f: os.path.join(RESULTS, f)
    ref = lambda f: git('show', f'HEAD:results/{f}'); new = lambda f: open(path(f), 'rb').read()
    J0, moved = json.loads(ref('paper_numbers.json')), []; J1 = RD.align(J0, json.loads(new('paper_numbers.json')), moved); A, B = dict(leaves(J0)), dict(leaves(J1))
    R = {'commit': head, 'date': time.strftime('%Y-%m-%d %H:%M'), 'computer': computer(), 'main': {}}
    print(f"Computer: {R['computer']['processor']}, {R['computer']['system']}; matrix routines: {R['computer']['matrix_routines']}\n")

    show = lambda D, p, ci, d: f'{D[p]:+.{d}f}' .replace('+', '' if d in (0, 4) else '+') + (f' ({D[ci[0]]:+.{d}f} to {D[ci[1]]:+.{d}f})' if ci else '')
    print(f"{'':44s}{'paper':>26s}{'this computer':>26s}")
    for lab, p, ci, d in MAIN:
        a, b = show(A, p, ci, d), show(B, p, ci, d); R['main'][lab] = [A[p], B[p]]; print(f'{lab:44s}{a:>26s}{b:>26s}')

    W0, W1 = table(ref('risk_information_rows.csv.gz')), table(new('risk_information_rows.csv.gz'))
    c0, c1 = below_cost(W0, table(ref('safety_first_audit_rows.csv'))), below_cost(W1, table(new('safety_first_audit_rows.csv')))
    for i, lab in enumerate(('Sales below cost, own fallback', 'Sales below cost, shared fallback')):
        a, b = [', '.join(str(c[w][i]) for w in c) for c in (c0, c1)]; R['main'][lab + ' (median, distribution, recent errors)'] = [a, b]; print(f'{lab:44s}{a:>26s}{b:>26s}')
    print('   (median, distribution, recent errors)\n')

    M = W0.merge(W1, on=KEY, suffixes=('_paper', '_here'), validate='one_to_one'); assert len(M) == len(W0) == len(W1); R['changed_sale_months'] = {}
    print('Sale months that change, of 60:')
    for w, lab in WAYS.items():
        d = M[M.way == w]; ch = d[d.k_B_paper != d.k_B_here]; sf = int((d.k_SF_paper != d.k_SF_here).sum())
        R['changed_sale_months'][w] = dict(monthly_rule=[f"{u.split('_')[-1]} {s}" for u, s in zip(ch.unique_id, ch.season)], safety_first=sf)
        print(f"  {lab:32s} monthly rule {len(ch)}{' (' + ', '.join(R['changed_sale_months'][w]['monthly_rule']) + ')' if len(ch) else ''}, safety-first rule {sf}")

    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    common = [k for k in A if k in B and num(A[k]) and num(B[k])]; other = sorted(set(A) ^ set(B))
    rel = np.array([0.0 if A[k] == B[k] or (math.isnan(A[k]) and math.isnan(B[k])) else abs(A[k] - B[k]) / max(abs(A[k]), abs(B[k]), 1e-12) for k in common])
    R['numbers'] = dict(compared=len(common), identical=int((rel == 0).sum()), within_0_1_percent=int((rel <= 1e-3).sum()), within_1_percent=int((rel <= 1e-2).sum()), only_in_one=len(other))
    print(f"\nNumbers in results/paper_numbers.json: {len(common):,} compared; {R['numbers']['identical']:,} identical, {R['numbers']['within_0_1_percent']:,} within 0.1 percent, {R['numbers']['within_1_percent']:,} within 1 percent; {len(other)} only in one of the two")

    with open(path('rerun_differences_by_field.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['entry', 'stored', 'here', 'absolute_difference', 'relative_difference'])
        for k, r in zip(common, rel):
            if r > 0:
                w.writerow([k.lstrip('/'), repr(A[k]), repr(B[k]), f'{abs(A[k] - B[k]):.6g}', f'{r:.6g}'])
    cross, total = RD.sides(dict(RD.leaves(J0)), dict(RD.leaves(J1)))
    R['only in one'] = other; R['lists in another order'] = moved; R['p-values'] = dict(total=total, on_another_side_of_0_05=[['/'.join(k), a, b] for k, a, b in cross])
    print(f'p-values on the other side of 0.05: {len(cross)} of {total:,}; lists in another order: {len(moved)}; every difference is in results/rerun_differences_by_field.csv')

    files = [f for f in git('ls-files', 'results', 'figures').decode().split('\n') if re.search(r'\.(csv|gz|json)$', f)]; same = 0
    for f in files:
        a, p = git('show', f'HEAD:{f}'), os.path.join(ROOT, f)
        if os.path.exists(p):
            b = open(p, 'rb').read(); same += (gzip.decompress(a) == gzip.decompress(b)) if f.endswith('.gz') else a.replace(b'\r\n', b'\n') == b.replace(b'\r\n', b'\n')
    R['files'] = dict(compared=len(files), identical=int(same)); print(f'Result files: {same} of {len(files)} identical')
    json.dump(R, open(path('rerun_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
