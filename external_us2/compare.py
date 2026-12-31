"""
The first three crops next to the new ones, for a figure and a table of the paper: the same comparisons and the lead of sales in parts by the size of the risk over half at harvest in each of
the crops, with the two methods of the protocol. Reads only yearly numbers that are stored (first_years.csv and results/second_test_years.csv) and results/second_test.json. Not one of the 31
registered files: written on December 31, 2026, while the registered run was going on. It gives descriptions and no test, and it changes nothing in results/second_test.json.
It also gives the size of today against the usual size (N - Y) for the harvests of 1984 to 2004 and of 2005 to 2025 by the definition of the protocol. In the part "parts of the data" of second_test.json the usual
size of the later period starts again in 2005, because the program cuts the data before it computes the usual size; the protocol takes all earlier harvests of the crop. No other number is concerned.
Usage: python external_us2/compare.py [folder with results/]
"""
import json
import os
import sys

import pandas as pd

import settings
settings.install()
import second_test as ST  # noqa: E402  (the registered program, for the two methods and the combined interval)

PAIRS = {'N - H': 'sales in parts by the size of the risk, over half at harvest', 'D - N': 'shape of the distribution', 'H - M': 'half at harvest, over the median', 'D - M': 'the distribution, over the median', 'Z - H': 'the size from past errors, over half at harvest',
         'Y - H': 'the usual size, over half at harvest', 'O - H': 'one sale by the size of the risk, over half at harvest', 'O - D': 'one sale by the size, against the whole distribution', 'N - Y': 'the size of today, over the usual size'}


def by_period(res):
    """N - Y for the two periods from the stored sales at relative risk aversion 4, in which the usual size is that of all earlier harvests of the crop."""
    d = pd.read_csv(os.path.join(res, 'second_test_sales.csv.gz')); out = {}
    for name, keep in (('harvests 1984 to 2004', d.season < 2005), ('harvests 2005 to 2025', d.season > 2004)):
        U = {w: ((1 - d[keep][f'V {w}'] ** -3) / 3).groupby([d[keep].season, d[keep].group]).mean().groupby(level=0).mean() for w in 'NY'}; c = {w: (1 - 3 * u.mean()) ** (-1 / 3) for w, u in U.items()}
        x = 100 * ((c['N'] + c['N'] ** 4 * (U['N'] - U['N'].mean())) - (c['Y'] + c['Y'] ** 4 * (U['Y'] - U['Y'].mean()))); out[name] = ST.told(x.to_numpy(), x.index.to_numpy())
    return out


def main(folder=None):
    res = os.path.join(folder or settings.HERE, 'results'); old, new = pd.read_csv(os.path.join(settings.HERE, 'first_years.csv'), index_col='harvest'), pd.read_csv(os.path.join(res, 'second_test_years.csv'), index_col='harvest')
    few = lambda o: {k: o[k] for k in ('mean', 'n', 'ci90', 'boot_t90', 'wide90', 'positive', 'negative', 'zero')}
    one = lambda T, k: few(ST.told(T[k].dropna().to_numpy(), T[k].dropna().index.to_numpy()))
    J = {'pairs': {k: {'meaning': PAIRS[k], 'first three crops': one(old, k), 'new crops': one(new, k)} for k in PAIRS}, 'single crops, N - H': {k[6:]: one(T, k) for T in (old, new) for k in T.columns if k.startswith('N - H ')},
         'N - Y by period, with the usual size of all earlier harvests': {k: few(o) for k, o in by_period(res).items()}}
    K = json.load(open(os.path.join(res, 'second_test.json')))['registered']; a, b = [v for k, v in K.items() if k.startswith('step')]
    far = max(abs(J['pairs'][k]['new crops'][q][i] - o[q][i]) for k, o in (('N - H', a), ('D - N', b)) for q in ('ci90', 'boot_t90') for i in (0, 1)); assert far < 1e-6, far          # the stored yearly numbers give the registered intervals again
    json.dump(J, open(os.path.join(res, 'compare.json'), 'w'), indent=1); print(f'the registered intervals come out again (largest difference {far:.1e})')
    for k, o in J['pairs'].items():
        print(f"{k}: first {o['first three crops']['mean']:+.2f} ({o['first three crops']['wide90'][0]:+.2f} to {o['first three crops']['wide90'][1]:+.2f}), new {o['new crops']['mean']:+.2f} ({o['new crops']['wide90'][0]:+.2f} to {o['new crops']['wide90'][1]:+.2f})")
    for k, o in J['single crops, N - H'].items():
        print(f"  {k}: {o['mean']:+.2f} ({o['wide90'][0]:+.2f} to {o['wide90'][1]:+.2f}), harvests {o['positive']}/{o['negative']}/{o['zero']}")
    for k, o in J['N - Y by period, with the usual size of all earlier harvests'].items():
        print(f"  N - Y, {k}: {o['mean']:+.2f} ({o['wide90'][0]:+.2f} to {o['wide90'][1]:+.2f})")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
