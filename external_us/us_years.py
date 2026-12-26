"""
The 42 yearly numbers behind the result of the U.S. test, from the stored sales (docs/analysis_spec_v1.28.md, part 3; added on December 26,
2026, after the result was known). Not one of the 21 registered files, and the registered test is not run again.

The route from the downloads to Table 9 of the paper:
  data/nass_*.csv, data/fedfunds.csv  -> us_panel.py    -> data/us_panel.csv        43 price series
  data/us_panel.csv                   -> us_forecast.py -> forecasts of 7 models    (138 MB, not stored; their average is results/us_ensemble.csv.xz)
  forecasts                           -> us_test.py     -> results/us_rows.csv.gz   every sale: way, rule, state, harvest, month k, value V, reference b
  results/us_rows.csv.gz              -> this program   -> results/us_years.csv     one row per harvest: states of a crop, then the three crops
  results/us_years.csv                -> mean of the 42 rows                         the estimates of Table 9
The yearly numbers are computed with the standard library only and compared with the registered output (results/us_results.json).

  main   recent errors (36 months) minus recalibrated distribution, monthly rule (B), gamma 2, points of the harvest price; also by crop
  U1     recalibrated distribution minus median treated as certain, the same rule
  U2     recent errors minus all past errors, the same rule
  U3     share of sales below the reference price under the safety-first rule (SF), median minus distribution, own fallback, percentage points
  U4     the same when all ways share one fallback
It also gives two descriptions of the main comparison that use the same yearly numbers (docs/analysis_spec_v1.28.md, parts 10 and 11, fixed before
they were computed): other weights for the crops, and the harvests of 2013 to 2025 only, next to the same seven models in Pakistan. Their 90 percent
intervals come from sign flips of whole harvests (code/paired_tests.py).
Outputs: results/us_years.csv, results/us_years.json
"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import paired_tests as PT  # noqa: E402

CROPS = ('wheat', 'corn', 'soybeans')
NAMES = ['main', 'main_wheat', 'main_corn', 'main_soybeans', 'U1', 'U2', 'U3', 'U4']


def sales(path):
    """(rule, variant, way) -> {(crop, state, harvest): (value, reference price or None)} for the ensemble at gamma 2, and for the safety-first rule."""
    out = defaultdict(dict)
    with gzip.open(path, 'rt', newline='') as f:
        for r in csv.DictReader(f):
            if r['forecaster'] == 'ens' and r['variant'] in ('base', 'common fallback') and (r['rule'] == 'SF' or float(r['gamma']) == 2):
                out[r['rule'], r['variant'], r['way']][r['crop'], r['unique_id'], int(r['season'])] = (float(r['V']), float(r['b']) if r['b'] else None)
    return out


def yearly(a, b, points):
    """Difference between two ways: the average over the states of a crop, then over the crops. Returns {harvest: number}, {(harvest, crop): number}, cases."""
    assert a.keys() == b.keys()
    cell = defaultdict(list)
    for k in a:
        cell[k[2], k[0]].append(points(a[k]) - points(b[k]))
    crop = {k: sum(v) / len(v) for k, v in cell.items()}
    return {y: sum(crop[y, c] for c in CROPS) / 3 for y in sorted({y for y, _ in crop})}, crop, {y: sum(len(v) for k, v in cell.items() if k[0] == y) for y in sorted({y for y, _ in crop})}


def main():
    S = sales(os.path.join(RES, 'us_rows.csv.gz')); value = lambda x: 100 * x[0]; below = lambda x: 100.0 * (x[0] < x[1] - 1e-12); B = lambda w: S['B', 'base', w]
    main_, crop, n = yearly(B('pr36'), B('recal'), value); Y = {'main': main_}
    for c in CROPS:
        Y[f'main_{c}'] = {y: crop[y, c] for y in main_}
    Y['U1'], Y['U2'] = yearly(B('recal'), B('median'), value)[0], yearly(B('pr36'), B('pr'), value)[0]
    for u, v in (('U3', 'base'), ('U4', 'common fallback')):
        Y[u] = yearly(S['SF', v, 'median'], S['SF', v, 'recal'], below)[0]
    years = sorted(main_); assert years == list(range(1984, 2026)) and sum(n.values()) == 1768
    with open(os.path.join(RES, 'us_years.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['harvest', 'state_seasons'] + NAMES)
        w.writerows([y, n[y]] + [f'{Y[c][y]:.6f}' for c in NAMES] for y in years)
    R = json.load(open(os.path.join(RES, 'us_results.json'))); reg = {'main': R['all crops']['primary'], **{f'main_{c}': R[c]['primary'] for c in CROPS}, **{f'U{i}': R['all crops']['secondary'][f'S{i}'] for i in (1, 2, 3, 4)}}
    for c in NAMES:
        v = [Y[c][y] for y in years]; far = max(abs(Y[c][y] - reg[c]['by_season'][str(y)]) for y in years); m = sum(v) / 42
        assert far < 1e-6 and abs(m - reg[c]['mean']) < 1e-6, (c, far, m, reg[c]['mean'])
        print(f"{c:14s} mean {m:+.4f}   plus {sum(x > 1e-9 for x in v):2d}  minus {sum(x < -1e-9 for x in v):2d}  zero {sum(abs(x) <= 1e-9 for x in v):2d}   largest difference from the registered output {far:.1e}")
    d = {k: value(B('pr36')[k]) - value(B('recal')[k]) for k in B('recal')}; plain = {y: [v for k, v in d.items() if k[2] == y] for y in years}
    line = lambda v: {'mean': sum(v) / len(v), 'ci90': list(PT.ci(v)), 'positive': sum(x > 1e-9 for x in v), 'negative': sum(x < -1e-9 for x in v), 'harvests': len(v)}
    late = [y for y in years if y >= 2013]; P = json.load(open(os.path.join(RES, 'bridge_pakistan.json')))['seven price-only models']['pr36 - recal']['mean']['by_season']
    # every state-season with the same weight: the yearly sums, scaled so that their mean over the 42 harvests is the plain mean of the 1,768
    J = {'weights': {'registered: every crop a third': line([Y['main'][y] for y in years]), 'wheat a half, corn and soybeans a quarter each': line([sum(a * Y[f'main_{c}'][y] for a, c in ((0.5, 'wheat'), (0.25, 'corn'), (0.25, 'soybeans'))) for y in years]),
                     'every state-season the same': line([42 / 1768 * sum(plain[y]) for y in years])},
         'harvests 2013 to 2025': {'Pakistan, wheat, seven models': line([P[str(y)] for y in late]), 'United States, wheat': line([Y['main_wheat'][y] for y in late]), 'United States, three crops': line([Y['main'][y] for y in late])},
         'all 42 harvests': {'United States, wheat': line([Y['main_wheat'][y] for y in years])}}
    json.dump(J, open(os.path.join(RES, 'us_years.json'), 'w'), indent=1)
    for g, q in J.items():
        for lab, o in q.items():
            print(f"{g}; {lab}: {o['mean']:+.3f} ({o['ci90'][0]:+.2f} to {o['ci90'][1]:+.2f}), plus {o['positive']}, minus {o['negative']} of {o['harvests']}")
    print('42 harvests,', sum(n.values()), 'state-seasons; every yearly number agrees with the registered output')


if __name__ == '__main__':
    main()
