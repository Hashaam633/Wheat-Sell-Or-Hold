"""
The second program (check2.py) once more, from the stored average of the seven models. The forecasts of the single models are too large for the repository, so a fresh copy has only their average, rounded to
six decimals. With the unrounded forecasts all sale values agree (results/check2.json, written right after the registered run). With the rounded average one of them falls on the other side of a tie: oats in
Wisconsin, harvest of 1986, the farmer who takes the size from past errors and decides a month before the sale. It enters no registered comparison. This program expects exactly that and stops if anything else
differs. Not one of the 31 registered files: written on December 31, 2026, after the registered run.
It also finds how much of the crop the farmer N (sales in parts by the size of the risk) sells in the harvest month, for each crop and in single harvests. The registered program stores this share for all crops
together only ("habits"); the average found here has to be the same.
Usage: python external_us2/check_average.py      Output: results/check2_from_average.json
"""
import csv
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import check2  # noqa: E402

TIE = "(('oats', 'oats_wisconsin', 1986), 'V Z, a month earlier')"

def sold_at_harvest(folder, res):
    """crop -> harvest -> mean over the states of the share, in percent, that the farmer N sells in the harvest month, with the parts of the second program."""
    rule = json.load(open(os.path.join(folder, 'panel_rule.json'))); out = {}
    with open(os.path.join(folder, 'fedfunds.csv'), newline='') as f:
        rate = {check2.number(a): float(b) / 100 + 0.05 for a, b in list(csv.reader(f))[1:]}
    for c in rule['crops that enter']:
        C, d = check2.Crop(c, folder, res, rule['share of months'], rule['longest run of missing months']), defaultdict(list)
        for u, y, t in C.cases():
            later, best, share = [check2.net(np.exp(C.law('N', u, t, j, check2.Z100)), j, rate[t]) for j in range(1, 9)], -math.inf, 1.0
            for s in reversed(check2.TENTHS):
                e = max(float(np.mean(check2.u4(s + (1 - s) * x))) for x in later)
                if e > best + 1e-12:
                    best, share = e, s
            d[y].append(100 * share)
        out[c] = {y: sum(v) / len(v) for y, v in sorted(d.items())}
    return out


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='us2_average_') as top:
        os.makedirs(os.path.join(top, 'results')); shutil.copytree(os.path.join(HERE, 'data'), os.path.join(top, 'data'))
        for f in ('second_test.json', 'second_test_sales.csv.gz', 'second_test_years.csv', 'ensemble.csv.xz'):
            shutil.copy(os.path.join(HERE, 'results', f), os.path.join(top, 'results', f))
        check2.main(os.path.join(top, 'data')); J = json.load(open(os.path.join(top, 'results', 'check2.json'))); H = sold_at_harvest(os.path.join(top, 'data'), os.path.join(top, 'results'))
    fine = J['source'] == 'stored average of the seven models' and J['examples'] == [TIE] and J['sales with another value'] == 1 and J['harvest of 2008, same signs'] and J['harvest of 2008, largest difference'] < 0.1 and all(v['same mean'] for v in J['comparisons'].values()) and J['reading'] == 3
    mean = lambda v: sum(v) / len(v); years = sorted({y for d in H.values() for y in d}); every = mean([mean([d[y] for d in H.values() if y in d]) for y in years]); stored = json.load(open(os.path.join(HERE, 'results', 'second_test.json')))['described']['habits']['in the month of the sale']['4']['N']['share sold in the harvest month, percent']
    J['share of the crop that the farmer N sells in the harvest month, percent'] = {'all crops': every, **{c: mean(list(d.values())) for c, d in H.items()}, **{str(y): {c: d[y] for c, d in H.items() if y in d} for y in (1996, 2008, 2025)}}
    print({k: (round(v, 1) if isinstance(v, float) else {c: round(x, 1) for c, x in v.items()}) for k, v in J['share of the crop that the farmer N sells in the harvest month, percent'].items()}, 'stored for all crops:', round(stored, 4)); fine = fine and abs(every - stored) < 0.02
    J['only the known tie differs'] = fine; json.dump(J, open(os.path.join(HERE, 'results', 'check2_from_average.json'), 'w'), indent=1)
    print('from the stored average:', J['sales with another value'], 'of', J['sales compared'], 'sales differs, the known tie; every registered comparison is the same' if fine else 'SOMETHING ELSE DIFFERS'); sys.exit(0 if fine else 1)
