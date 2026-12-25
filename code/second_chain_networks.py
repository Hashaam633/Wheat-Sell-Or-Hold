"""
Added in v1.25: the 15 new trainings of DeepAR and the transformer (and the three means of five starts), computed a second time.

results/deep_refits.json comes from code/deep_refits.py, which uses the functions of the paper. This script uses only the second program,
code/second_chain.py, which shares no code with them. For every run it puts the new forecasts of the two networks (and in the runs without
the Lahore-Multan average the stored refits of LightGBM and the forest) among the eleven models, rebuilds the ensemble, its recalibration
and the past errors, and decides all 60 sales of the median, the recalibrated distribution and the recent errors under the monthly rule and
under the safety-first rule with its own and with the shared fallback. Every sale month must equal the one in results/deep_refits_sales.csv, with
one exception: under the safety-first rule the two programs may differ where the chance of a sale below the cost stands on the limit of 10
percent and is decided by a forecast level that lies within 0.001 percent of the cost (the paper's program rounds forecasts to five decimals).
Output: results/second_chain_networks.json
"""
import csv
import glob
import gzip
import json
import lzma
import math
import os
import re
import types

import second_chain as SC

WAYS, LOWEST = ('median', 'recal', 'pr36'), 0.01                                    # docs/analysis_spec_v1.24.md, part 6: no forecast below 1 percent of the price
MARK = '# ---- recalibration: before each origin'


def read(path):
    op = lzma.open if path.endswith('.xz') else gzip.open
    with op(path, 'rt', newline='') as f:
        for r in csv.DictReader(f):
            if r['unique_id'] in SC.series:
                m, o = SC.series[r['unique_id']], SC.month(r['origin']); p = SC.price[(m, o)]
                yield (m, o, int(r['h'])), r['model'], sorted(math.log(max(float(r[f'q{x:.2f}']) / p, LOWEST)) for x in SC.LEVELS)


def program_with(members):
    """The second program with other forecasts: its source from the recalibration on, run again on them."""
    source = open(SC.__file__, encoding='utf8').read(); cut = source.index(MARK); new = types.ModuleType('second_chain_with_new_networks'); new.__file__ = SC.__file__
    new.__dict__.update({k: v for k, v in SC.__dict__.items() if not k.startswith('__')}); new.members = members
    new.Q = {k: SC.np.mean([v[n] for n in sorted(v)], axis=0) for k, v in members.items() if len(v) == 11}
    exec(compile(source[cut:], 'second_chain, second part', 'exec'), new.__dict__)
    return new


def distance_to_the_cost(P, w, m, s, first, last):
    """The smallest relative distance between the cost and any forecast level in the months in which the two programs could part."""
    may = SC.month(f'{s}-05'); r = SC.policy[may] + 0.05; p0 = SC.price[(m, may)]; b = SC.cost[s] / p0
    return min(abs(float(x) - b) / b for k in range(first, min(last, 7) + 1) for j in range(k + 1, 9) for x in SC.net(SC.price[(m, may + k)] / p0 * P.ratios(w, m, may + k, j - k), j, r))


def main():
    files = {re.sub(r'\.csv\.\w+$', '', os.path.basename(p)): p for p in sorted(glob.glob(os.path.join(SC.RES, 'deep_refits', '*_seed?.csv.*')))}
    if not files:
        print('no runs in results/deep_refits: nothing to do'); return
    runs = {n: {(k, m): q for k, m, q in read(p)} for n, p in files.items()}
    for v in sorted({n.split('_seed')[0] for n in runs}):
        five = [d for n, d in runs.items() if n.split('_seed')[0] == v]; assert len(five) == 5
        runs[f'{v}_mean of five'] = {k: [sum(x) / 5 for x in zip(*(d[k] for d in five))] for k in five[0]}
    trees = {(k, m): q for k, m, q in read(os.path.join(SC.RES, 'no_average_forecasts.csv.gz'))}
    stored = {(r['run'], r['way'], SC.series[r['unique_id']], int(r['season'])): r for r in SC.rows(os.path.join(SC.RES, 'deep_refits_sales.csv'))}
    cells = [(m, s) for s in range(2013, 2026) for m in SC.MARKETS if (m, SC.month(f'{s}-05'), 8) in SC.Q]; assert len(cells) == 60
    out, compared, different = {}, 0, []
    for n, new in runs.items():
        mem = {k: dict(v) for k, v in SC.members.items()}
        for (k, m), q in {**new, **(trees if n.startswith('no_average') else {})}.items():
            if k in mem and m in mem[k]:
                mem[k][m] = q
        P = program_with(mem); value, below = {}, {}
        for w in WAYS:
            b_own = b_shared = 0
            for c in cells:
                k, v = P.monthly_rule(w, *c); ko, vo, b = P.safety_rule(w, *c, False); ks, vs, _ = P.safety_rule(w, *c, True); value[(w, *c)] = v; r = stored[(n, w, *c)]
                b_own += vo < b - 1e-12; b_shared += vs < b - 1e-12; compared += 3
                for lab, x, col in (('monthly', k, 'k_B'), ('safety first, own fallback', ko, 'k_SF'), ('safety first, shared fallback', ks, 'k_shared')):
                    if x != int(r[col]):
                        a = min(x, int(r[col])); gap = distance_to_the_cost(P, w, *c, a, a) if lab != 'monthly' else 1.0
                        different.append({'run': n, 'way': w, 'market': c[0], 'season': c[1], 'rule': lab, 'months here': x, 'months stored': int(r[col]), 'distance of the nearest level to the cost': gap})
            below[w] = [b_own, b_shared]
        year = lambda w, s: sum(value[(w, *c)] for c in cells if c[1] == s) / sum(c[1] == s for c in cells)
        out[n] = {'below cost, own and shared fallback': below}
        for lab, a, b in (('recal - median', 'recal', 'median'), ('pr36 - recal', 'pr36', 'recal'), ('pr36 - median', 'pr36', 'median')):
            d = [100 * (year(a, s) - year(b, s)) for s in range(2013, 2026)]; d = [x if abs(x) > 1e-6 else 0.0 for x in d]
            out[n][lab] = {'mean': sum(d) / 13, 'interval_90': SC.interval(d), 'by_season': {str(s): round(x, 6) for s, x in zip(range(2013, 2026), d)}}
        print(n, {k: round(v['mean'], 2) for k, v in out[n].items() if 'mean' in v}, below, flush=True)
    json.dump({'sales_compared': compared, 'different': len(different), 'which': different, 'runs': out}, open(os.path.join(SC.RES, 'second_chain_networks.json'), 'w'), indent=1)
    print(f'{compared:,} sale months compared, {len(different)} different', different); assert all(d['distance of the nearest level to the cost'] < 1e-5 for d in different)


if __name__ == '__main__':
    main()
