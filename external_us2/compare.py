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

import numpy as np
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


def prices(folder, res):
    """Three descriptions that the text on the result needs: the average price after the harvest of 2008, how much the price of each crop moves in the four months after the harvest, and the harvests in which
    sales in parts by the size of the risk lost most against half at harvest."""
    sales = pd.read_csv(os.path.join(res, 'second_test_sales.csv.gz')); old = pd.read_csv(os.path.join(settings.HERE, '..', 'external_us', 'results', 'us_orders_sales.csv.gz')); old = old[['place', 'group', 'season']].drop_duplicates()
    out, move = {}, {}
    for S, path in ((old, os.path.join(settings.HERE, '..', 'external_us', 'data', 'us_panel.csv')), (sales, os.path.join(folder or settings.HERE, 'data', 'us_panel.csv'))):
        P = pd.read_csv(path, dtype={'ym': str}); P['t'] = P.ym.str[:4].astype(int) * 12 + P.ym.str[5:7].astype(int) - 1; price = P.set_index(['unique_id', 't']).y; base = P.groupby('unique_id').base.first()
        for c, d in S.groupby('group'):
            x = [[price[u, 12 * y + base[u] - 1 + k] for k in range(9)] for u, y in zip(d.place, d.season)]; x = pd.DataFrame(x, index=pd.MultiIndex.from_arrays([d.place, d.season])); move[c] = float(np.log(x[4] / x[0]).groupby(level=0).std(ddof=1).mean())
            if 2008 in set(d.season):
                z = x[x.index.get_level_values(1) == 2008]; out[c] = [round(float(v), 6) for v in 100 * z.div(z[0], axis=0).mean()]
    Y = pd.read_csv(os.path.join(res, 'second_test_years.csv'), index_col='harvest'); worst = Y['N - H'].nsmallest(5).index; crops = [k for k in Y.columns if k.startswith('N - H ')]
    plan = json.load(open(os.path.join(settings.HERE, 'results', 'planning.json')))['in the month of the sale']
    return {'harvest of 2008: average price, harvest month = 100': out, 'standard deviation of the log price change over the four months after the harvest month, mean of the states': move,
            'state-seasons in which the median’s advice waits beyond the harvest month, percent': {c: 100 * float((d['V M'] != 1).mean()) for c, d in sales.groupby('group')},                       # a sale at harvest has the value 1
            'harvests with the largest losses of N against H': {str(y): {k[6:] or 'all': float(Y.loc[y, k]) for k in ['N - H'] + crops if pd.notna(Y.loc[y, k])} for y in worst},
            'planned half of the interval of step 1': {k: v['half of the length of the interval, step 1'] for k, v in plan.items() if k.startswith('4 crops')}, 'planned chance of step 1': {k: v['step 1 holds'] for k, v in plan.items() if k.startswith('4 crops')}}


def main(folder=None):
    res = os.path.join(folder or settings.HERE, 'results'); old, new = pd.read_csv(os.path.join(settings.HERE, 'first_years.csv'), index_col='harvest'), pd.read_csv(os.path.join(res, 'second_test_years.csv'), index_col='harvest')
    few = lambda o: {k: o[k] for k in ('mean', 'n', 'ci90', 'boot_t90', 'wide90', 'positive', 'negative', 'zero')}
    one = lambda T, k: few(ST.told(T[k].dropna().to_numpy(), T[k].dropna().index.to_numpy()))
    J = {'pairs': {k: {'meaning': PAIRS[k], 'first three crops': one(old, k), 'new crops': one(new, k)} for k in PAIRS}, 'single crops, N - H': {k[6:]: one(T, k) for T in (old, new) for k in T.columns if k.startswith('N - H ')},
         'N - Y by period, with the usual size of all earlier harvests': {k: few(o) for k, o in by_period(res).items()}, **prices(folder, res)}
    K = json.load(open(os.path.join(res, 'second_test.json')))['registered']; a, b = [v for k, v in K.items() if k.startswith('step')]
    far = max(abs(J['pairs'][k]['new crops'][q][i] - o[q][i]) for k, o in (('N - H', a), ('D - N', b)) for q in ('ci90', 'boot_t90') for i in (0, 1)); assert far < 1e-6, far          # the stored yearly numbers give the registered intervals again
    json.dump(J, open(os.path.join(res, 'compare.json'), 'w'), indent=1); print(f'the registered intervals come out again (largest difference {far:.1e})')
    for k, o in J['pairs'].items():
        print(f"{k}: first {o['first three crops']['mean']:+.2f} ({o['first three crops']['wide90'][0]:+.2f} to {o['first three crops']['wide90'][1]:+.2f}), new {o['new crops']['mean']:+.2f} ({o['new crops']['wide90'][0]:+.2f} to {o['new crops']['wide90'][1]:+.2f})")
    for k, o in J['single crops, N - H'].items():
        print(f"  {k}: {o['mean']:+.2f} ({o['wide90'][0]:+.2f} to {o['wide90'][1]:+.2f}), harvests {o['positive']}/{o['negative']}/{o['zero']}")
    for k in list(J)[3:]:
        print(f'  {k}:', json.dumps(J[k])[:900])
    for k, o in J['N - Y by period, with the usual size of all earlier harvests'].items():
        print(f"  N - Y, {k}: {o['mean']:+.2f} ({o['wide90'][0]:+.2f} to {o['wide90'][1]:+.2f})")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
