"""
Added in v1.25 (docs/analysis_spec_v1.25.md, part 2): where the numbers of a co-author's Apple computer differ from the stored ones.

A co-author ran the whole analysis at commit a0ff63a (c57add1 in the present history; the code and results of draft v1.22) on an Apple M1
with rerun/rerun_on_mac.sh. His report was made there by code/compare_run.py. This script goes through the two sets of numbers entry by
entry. It answers four questions: are the totals of the report right, which forecasting models differ at all, why do some entries exist on
one side only, and which p-values lie on different sides of 0.05. The report compares lists by position. Two lists are sorted by a score, and
two nearly tied models trade places in them on the Mac; here such lists are first put into the same order (align).

Input : docs/rerun_apple_m1/ (rerun_report.json and paper_numbers_mac.json.gz from the co-author; paper_numbers_reference.json.gz, the
        stored numbers of the same commit)
Output: docs/rerun_apple_m1/differences.csv (every number that is not identical), results/rerun_differences.json
"""
import csv
import gzip
import json
import math
import os
import re

from paths import RESULTS

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'rerun_apple_m1')
P_FIELD, NOT_P = re.compile(r'^(?:.*_)?p(?:value)?(?:_.*)?$'), {'p_below', 'mean_p', 'p_may_mean_rs'}      # p_below and mean_p are forecast chances


def leaves(x, p=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + (str(i),))
    else:
        yield p, x


def align(a, b, moved, p=()):
    """b with every list of records in the order of a, if both hold the same models once each. Adds the paths of reordered lists to moved."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: align(a[k], v, moved, p + (str(k),)) if k in a else v for k, v in b.items()}
    if isinstance(a, list) and isinstance(b, list):
        name = lambda x: [r.get('model') if isinstance(r, dict) else None for r in x]
        x, y = name(a), name(b)
        if None not in x + y and x != y and sorted(x) == sorted(y) and len(set(x)) == len(x):
            b = [b[y.index(m)] for m in x]; moved.append('/'.join(p))
        return [align(a[i], v, moved, p + (str(i),)) if i < len(a) else v for i, v in enumerate(b)]
    return b


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def relative(a, b):
    """The distance as a share of the larger number, as in compare_run.py."""
    return 0.0 if a == b or (math.isnan(a) and math.isnan(b)) else abs(a - b) / max(abs(a), abs(b), 1e-12)


def is_p_value(path, v):
    name = [k for k in path if not k.isdigit()][-1]
    return bool(P_FIELD.match(name)) and name not in NOT_P and not name.endswith('_lt_05') and 0 <= v <= 1


def sides(A, B):
    """The p-values that lie below 0.05 on one side only: (path, stored, Mac), and the number of all p-values."""
    both = [k for k in A if k in B and is_number(A[k]) and is_number(B[k]) and is_p_value(k, A[k]) and 0 <= B[k] <= 1]
    return [(k, A[k], B[k]) for k in both if (A[k] < 0.05) != (B[k] < 0.05)], len(both)


def main():
    load = lambda f: json.loads(gzip.open(os.path.join(FOLDER, f)).read())
    ref, mac = load('paper_numbers_reference.json.gz'), load('paper_numbers_mac.json.gz'); rep = json.load(open(os.path.join(FOLDER, 'rerun_report.json')))
    A, B = dict(leaves(ref)), dict(leaves(mac)); common = [k for k in A if k in B and is_number(A[k]) and is_number(B[k])]
    rel = {k: relative(A[k], B[k]) for k in common}
    n = dict(compared=len(common), identical=sum(r == 0 for r in rel.values()), within_0_1_percent=sum(r <= 1e-3 for r in rel.values()), within_1_percent=sum(r <= 1e-2 for r in rel.values()), only_in_one=len(set(A) ^ set(B)))
    assert n == rep['numbers'], (n, rep['numbers'])
    J = {'commit': rep['commit'], 'date': rep['date'], 'computer': rep['computer'], 'numbers': n, 'files': rep['files'], 'changed_sale_months': rep['changed_sale_months'], 'main': rep['main']}

    moved = []; mac = align(ref, mac, moved); B = dict(leaves(mac)); rel = {k: relative(A[k], B[k]) for k in common}      # from here on model by model
    J['lists in another order'] = moved

    one = {'/'.join(k) for k in set(A) ^ set(B)}
    lists = {k for k in one if re.match(r'correction_v16/models(_month)?/\d+$', k)}; tie = {k for k in one if re.match(r'guarantee_diagnostics/.*/zero/top_harvests/201[67]$', k)}
    assert lists | tie == one
    J['entries on one side only'] = {'list of models whose sales differ from an archived draft': len(lists), 'exact tie between two harvests': len(tie)}
    J['words or flags that differ'] = sum(A[k] != B[k] for k in A if k in B and not (is_number(A[k]) and is_number(B[k])))

    # which forecasting models differ at all: every score and every value of the decision tables, model by model
    J['by model'] = {}
    for m in [r['model'] for r in ref['fc']]:
        base = lambda r: r.get('model') in (m, m + '+R')
        x = [(('fc', i), r) for i, r in enumerate(ref['fc']) if base(r)] + [(('prob_point_by_model', i), r) for i, r in enumerate(ref['prob_point_by_model']) if base(r)]
        v = [(a, b) for (t, i), r in x for (_, a), (_, b) in zip(leaves(r), leaves(mac[t][i])) if is_number(a)]
        J['by model'][m] = {'numbers': len(v), 'different': sum(relative(a, b) > 0 for a, b in v)}

    cross, total = sides(A, B); cross.sort(key=lambda z: (z[1] >= 0.05, z[0]))
    J['p-values'] = {'total': total, 'on another side of 0.05': len(cross), 'no longer below': sum(a < 0.05 for _, a, _ in cross), 'now below': sum(b < 0.05 for _, _, b in cross),
                     'which': [{'field': '/'.join(k), 'stored': a, 'mac': b} for k, a, b in cross]}
    rows = [{'share': a['C'], 'month': a['T'], 'credit': a['credit'], 'stored': a['m5s'], 'p stored': a['p_m5s'], 'mac': b['m5s'], 'p mac': b['p_m5s'], 'gap m5 stored': a['gap_m5'], 'p gap m5 stored': a['p_gap_m5'], 'gap m5 mac': b['gap_m5'], 'p gap m5 mac': b['p_gap_m5']}
            for a, b in zip(ref['cash_credit']['cash'], mac['cash_credit']['cash'])]
    J['cash needs, M5 minus SARIMA'] = rows
    a, b = (d['cash_credit']['m5_by_season'] for d in (ref, mac))                                          # exported by harvest for five of the scenarios
    J['cash needs, harvests in which M5 differs'] = {k: {s: [a[k][s], b[k][s]] for s in a[k] if abs(a[k][s] - b[k][s]) > 1e-6} for k in a}
    J['error windows, recent errors minus distribution'] = {w: {n_: {k: d['risk_pair']['stress'][f'window {w}|{w} - recal'][k] for k in ('mean', 'ci90')} for n_, d in (('stored', ref), ('mac', mac))} for w in ('pr24', 'pr36', 'pr48', 'pr60', 'pr')}
    # the same results as in theory_checks.json, 'kernel': one column for the Mac beside the two settings of the reference computer
    K, h6 = mac['theory_checks']['kernel']['stored'], [next(r for r in d['primary_test_rows'] if r['test'].startswith('H6: M5 vs SARIMA (prob)')) for d in (ref, mac)]
    J['apple'] = {**K, 'm5 - sarima': {'mean': h6[1]['mean_diff_pp'], 'ci90': [h6[1]['ci90_signflip_lo'], h6[1]['ci90_signflip_hi']], 'p_greater': h6[1]['p_one_sided'], 'positive': h6[1]['wins'], 'negative': h6[1]['losses'], 'zero': h6[1]['seasons'] - h6[1]['n_nonzero']},
                  'scores': {k: rep['main'][v][1] for k, v in (('median', 'Score of the median'), ('recal', 'Score of the recalibrated distribution'), ('pr36', 'Score of the median with recent errors'))}}
    st = [k for k in ref['risk_pair']['stress'] if re.match(r'gamma \d\|pr\d* - recal$', k)]; out = lambda d: sorted(k for k in st if not d['risk_pair']['stress'][k]['ci90'][0] <= 0 <= d['risk_pair']['stress'][k]['ci90'][1])
    J['error windows and risk aversion'] = {'combinations': len(st), 'interval without zero, stored': out(ref), 'interval without zero, mac': out(mac),
                                            'mac': {k: {q: mac['risk_pair']['stress'][k][q] for q in ('mean', 'ci90')} for k in sorted(set(out(ref)) | set(out(mac)))}}
    J['checks passed there'] = {'number checks': 611, 'unit tests': 29}                                    # from the last lines of the co-author's log

    with open(os.path.join(FOLDER, 'differences.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['entry', 'stored', 'mac', 'absolute_difference', 'relative_difference'])
        for k in common:
            if rel[k] > 0:
                w.writerow(['/'.join(k), repr(A[k]), repr(B[k]), f'{abs(A[k] - B[k]):.6g}', f'{rel[k]:.6g}'])
    json.dump(J, open(os.path.join(RESULTS, 'rerun_differences.json'), 'w'), indent=1)
    print(f"{n['compared']:,} numbers: {n['identical']:,} identical, {n['compared'] - n['within_1_percent']:,} more than 1 percent apart; totals as in the report")
    print('models with any difference:', {m: f"{v['different']} of {v['numbers']}" for m, v in J['by model'].items() if v['different']}, '| none:', [m for m, v in J['by model'].items() if not v['different']])
    print(f"p-values: {total:,}; on another side of 0.05: {len(cross)} ({J['p-values']['no longer below']} no longer below, {J['p-values']['now below']} now below)")
    print('M5 minus SARIMA with a cash need, p below 0.05:', sum(r['p stored'] < 0.05 for r in rows), 'stored,', sum(r['p mac'] < 0.05 for r in rows), 'on the Mac, of', len(rows))


if __name__ == '__main__':
    main()
