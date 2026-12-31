"""
Control before the registration: the program of the second test, run on the three crops of the first test, must give the numbers that the paper already has (external_us/results/us_split.json, us_orders.json). It uses the stored average forecast (external_us/results/us_ensemble.csv.xz) and nothing of the new crops. The first test is not run again.
Usage: python external_us2/control.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import settings
C = settings.install('first')
import second_test as T  # noqa: E402

RES = os.path.join(settings.FIRST_TEST, 'results')


def average(N):
    E = pd.read_csv(os.path.join(RES, 'us_ensemble.csv.xz'), header=0, names=['unique_id', 'origin', 'h'] + T.UT.QC); E = E[E.unique_id.isin(N.states)].copy(); E['o'] = pd.PeriodIndex(E.origin, freq='M')
    t = [o + int(h) for o, h in zip(E.o, E.h)]; at = N.actual; E['h'] = E.h.astype(int); E['model'] = 'ens'
    E['y'] = [np.log(at[u, b] / at[u, a]) if (u, b) in at else np.nan for u, a, b in zip(E.unique_id, E.o, t)]; E['masked'] = [(u, a) in N.gap or (u, b) in N.gap for u, a, b in zip(E.unique_id, E.o, t)]
    return E[['model', 'unique_id', 'o', 'h'] + T.UT.QC + ['y', 'masked']].reset_index(drop=True)


def main():
    old, more = (json.load(open(os.path.join(RES, f))) for f in ('us_split.json', 'us_orders.json')); S, left, Qs, errors = T.study(os.path.join(settings.FIRST_TEST, 'data'), C.CROPS, average); far, n = 0.0, 0
    assert len(S.r) == old['cases'] and len(S.years) == old['harvests'], (len(S.r), len(S.years))
    for time, before in (('in the month of the sale', False), ('a month before the sale', True)):
        for g in T.VS.GAMMAS:
            V, _ = T.farmers(S, g, before, settings.WRONG if g == T.G and not before else ())
            for lab, (a, b) in T.VS.PARTS.items():
                new, was = T.VS.compare(S, V[a], V[b], g, True)['sure'], old[time]['gamma'][str(g)][lab]['sure']; far = max(far, abs(new['mean'] - was['mean']), *(abs(x - y) for x, y in zip(new['wide90'], was['wide90']))); n += 3
                if g == T.G:
                    print(f"{time}, {lab}: {T.text(new)}")
            for lab, (a, b) in T.LINES.items():
                if lab not in T.VS.PARTS:
                    new, was = T.VS.compare(S, V[a], V[b], g, True)['sure'], more[time]['gamma'][str(g)][lab]['sure']; far = max(far, abs(new['mean'] - was['mean']), *(abs(x - y) for x, y in zip(new['wide90'], was['wide90']))); n += 3
                    if g == T.G:
                        print(f"{time}, {lab}: {T.text(new)}")
            if g == T.G and not before:
                for f in settings.WRONG:
                    new, was = T.VS.compare(S, V[f'N x {f:g}'], V['H'], g, True)['sure'], old[time]['another size of the risk'][str(g)][str(f)]['over H']['sure']; far = max(far, abs(new['mean'] - was['mean'])); n += 1
    J, V, _, Y = T.registered(S, T.first_years()); first = T.first_years()
    far2 = max(abs(Y.set_index('harvest')[c] - first[c]).max() for c in Y.columns if c != 'harvest')
    print(f'{n} numbers compared with the stored ones: largest difference {far:.1e}; {42 * (Y.shape[1] - 1)} yearly numbers: largest difference {far2:.1e}')
    print('reading of the two steps on the old crops (not a test, the numbers were known):', J['reading'], {k: round(p, 4) for k, p in J['p-values of the two steps'].items()})
    Z = J['the harvest of 2008']; print('the harvest of 2008 on the old crops:', {k: round(v, 2) for k, v in Z['size of the risk at harvest, four months ahead'].items()}); [print(f'  {t}:', {k: round(v, 2) for k, v in Z[t]['all crops'].items()}, Z[t]['sign as expected'], {c: {k: round(v, 1) for k, v in o.items()} for c, o in Z[t]['each crop'].items()}) for t in ('in the month of the sale', 'a month before the sale')]
    assert far < 1e-6 and far2 < 1e-6; print('the program gives the numbers of the paper')


if __name__ == '__main__':
    sys.exit(main())
