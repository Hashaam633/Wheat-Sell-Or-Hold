"""
Exploratory (added in v1.35; defined in docs/analysis_spec_v1.35.md before it was run; two reviews of v1.34 had already shown the main numbers): every version of the advice against one rival, the farmer
who sells half at harvest, at both times of decision; what is left of each lead without the harvest of 2008; and one sale by the size of the risk against the whole distribution.

Versions, all with the same median forecast and the same risk aversion:
  N  the size of the risk from the forecast, sales in parts        D  the whole recalibrated distribution, sales in parts        O  the size from the forecast, one sale
  Z  the size of the errors of the last 36 months, sales in parts  S  the discount of Equation 5 with the variance of these errors, one sale
  Y  the usual size (mean variance of all earlier harvests), sales in parts        H  the rival: half at harvest, the other half on the median's advice
Unit and intervals as in code/value_split.py. The sales are the stored ones. Only the discount with decisions a month before the sale is computed again; its sales were not stored before.
Inputs: results/split_orders_sales.csv, results/value_split_sales.csv, external_us/results/us_orders_sales.csv.gz, external_us/results/us_split_sales.csv.gz, and the forecasts of the main comparisons
Outputs: results/versions_over_half.json, results/discount_sales.csv.gz
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import utility_value as UV
import value_split as VS
from paths import RESULTS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'external_us'))
import us_utility as UU  # noqa: E402

US = RESULTS + '../external_us/results/'
FILES = {'Pakistan': (RESULTS + 'split_orders_sales.csv', RESULTS + 'value_split_sales.csv', False), 'United States': (US + 'us_orders_sales.csv.gz', US + 'us_split_sales.csv.gz', True)}
TIMES = {'in the month of the sale': 0, 'a month before the sale': 1}
VERSIONS = {'N': 'size of the forecast, in parts', 'D': 'whole distribution, in parts', 'O': 'size of the forecast, one sale', 'Z': 'size of past errors, in parts', 'S': 'discount from past errors, one sale', 'Y': 'usual size, in parts'}
SPECIAL, TOP = 2008, 10
SAME = 1e-5                                      # percent of the harvest price: below it two sales are the same, because the stored sales have eight digits (the second program found this)


def text(o):
    lo, hi = o.get('wide90', o['ci90']); return f"{o['mean']:+.2f} ({lo:+.2f} to {hi:+.2f})"


def sales(S, new, old, before, g):
    """Value of the whole crop for every farmer, in the order of the study."""
    key = ['season', 'group', 'place']; at = pd.MultiIndex.from_frame(S.index[key])
    pick = lambda T, **k: T[np.logical_and.reduce([T[n] == v for n, v in k.items()])].set_index(key).V.reindex(at).to_numpy()
    V = {'M': pick(old, before=before, way='median')}; V['H'] = VS.HALF + (1 - VS.HALF) * V['M']; V |= {n: pick(new, before=before, gamma=g, farmer=n) for n in 'OYN'}; V |= {'Z': pick(old, before=before, gamma=g, way='size'), 'D': pick(old, before=before, gamma=g, way='recal')}
    V['S'] = V['M'] if g == 1 else (S.lagged if before else S.sales)('one number', g)[1]; V['D1'] = (S.lagged if before else S.sales)('recal', g)[1]; assert all(np.isfinite(v).all() for v in V.values()); return V


def yearly(S, a, b, g):
    return 100 * (VS.contributions(S.annual(UV.util(a, g)), g) - VS.contributions(S.annual(UV.util(b, g)), g))


def versus(S, a, b, g, combined):
    """The difference of the sure amounts; in how many harvests the mean utility of the first farmer was higher, lower or the same; the difference without the harvest of 2008; and what this harvest
    contributes on its own."""
    U, W, d = S.annual(UV.util(a, g)), S.annual(UV.util(b, g)), yearly(S, a, b, g); keep = S.years != SPECIAL; e = 100 * (U - W)
    o = {'all harvests': UV.line(d, S.years, combined), 'harvests ahead, behind, equal, by mean utility': [int((e > SAME).sum()), int((e < -SAME).sum()), int((np.abs(e) <= SAME).sum())]}
    if not keep.all():
        o['without 2008'] = VS.some(U, W, S.years, g, keep, combined); o['2008 alone'] = float(d[~keep][0])
    return o


def special(S, V):
    """The size of the risk in the forecast against the usual size, harvest by harvest, and the lead of N over Y in the harvests with the most unusual risk."""
    i = UV.PAIR.index((0, 4)); mean = lambda z: pd.Series(z[:, i, 0]).groupby([S.index.season, S.index.group]).mean().groupby(level=0).mean(); r = mean(VS.spread(S.q['recal'])) / mean(VS.typical(S, False)); high = list(r.sort_values(ascending=False).index[:TOP])
    o = {'size of the forecast over the usual size, at harvest for four months ahead': {str(y): float(v) for y, v in r.items()}, 'harvests with the highest ratio': [int(y) for y in high]}; other = np.isin(S.years, [y for y in high if y != SPECIAL])
    for time, before in TIMES.items():
        d = yearly(S, V[before, 4]['N'], V[before, 4]['Y'], 4); o[f'lead over the usual size in the others of these harvests, {time}'] = {'harvests': int(other.sum()), 'mean': float(d[other].mean())}
    w = ((S.index.group == 'wheat') & (S.index.season == SPECIAL)).to_numpy(); o['wheat, harvest of 2008: average price, harvest month = 100'] = [float(x) for x in 100 * S.R[w].mean(0)]; o['states'] = int(w.sum()); return o


def main():
    J, rows = {'versions': VERSIONS}, []
    for land, (a, b, combined) in FILES.items():
        S = UU.study() if combined else UV.pakistan()[0]
        if combined:
            UU.registered(S)
        new, old, V, o = pd.read_csv(a), pd.read_csv(b), {}, {}; J[land] = o
        for time, before in TIMES.items():
            q = o[time] = {'over half at harvest': {n: {} for n in VERSIONS}, 'one test over gamma 1 to 5': {}, 'one sale by the size against the whole distribution, O - D': {}}
            for g in VS.GAMMAS:
                W = V[before, g] = sales(S, new, old, before, g); rows.append(S.index[['group', 'place', 'season']].assign(land=land, before=before, gamma=g, V=W['S']))
                for n in VERSIONS:
                    q['over half at harvest'][n][str(g)] = versus(S, W[n], W['H'], g, combined)
                q['one sale by the size against the whole distribution, O - D'][str(g)] = versus(S, W['O'], W['D'], g, combined)
            for n in VERSIONS:
                q['one test over gamma 1 to 5'][n] = UV.joint(np.column_stack([100 * (S.annual(UV.util(V[before, g][n], g)) - S.annual(UV.util(V[before, g]['H'], g))) for g in VS.GAMMAS]))
            W = V[before, 4]; q['shape in parts minus shape with one sale, gamma 4'] = UV.line(yearly(S, W['D'], W['N'], 4) - yearly(S, W['D1'], W['O'], 4), S.years, combined); q['shape with one sale, gamma 4'] = UV.line(yearly(S, W['D1'], W['O'], 4), S.years, combined)
            print(f'{land}, {time}, gamma 4, lead over half at harvest')
            for n, name in VERSIONS.items():
                x = q['over half at harvest'][n]['4']; z = x['all harvests']; t = q['one test over gamma 1 to 5'][n]
                print(f"  {n} {name}: {text(z)}, harvests ahead/behind/equal {'/'.join(map(str, x['harvests ahead, behind, equal, by mean utility']))}, without one harvest {z['without one harvest'][0]:+.2f} to {z['without one harvest'][1]:+.2f}" + (f"; without 2008 {text(x['without 2008'])}; 2008 alone {x['2008 alone']:+.1f}" if 'without 2008' in x else '')
                      + f"; one test p {t['p, average']:.3f}, {t['p, largest']:.3f}; other gammas " + ' | '.join(f"{g} {text(q['over half at harvest'][n][g]['all harvests'])}" for g in '1235'))
            x = q['one sale by the size against the whole distribution, O - D']; print('  O - D: ' + ' | '.join(f"{g} {text(x[g]['all harvests'])}" for g in '12345') + (f"; gamma 4 without 2008 {text(x['4']['without 2008'])}, 2008 alone {x['4']['2008 alone']:+.1f}" if 'without 2008' in x['4'] else ''))
            print('  shape with one sale', text(q['shape with one sale, gamma 4']), '| shape in parts minus shape with one sale', text(q['shape in parts minus shape with one sale, gamma 4']))
        if combined:
            o['what was special about 2008'] = special(S, V); print(json.dumps({k: v for k, v in o['what was special about 2008'].items() if not k.startswith('size of the forecast')})); print({y: round(v, 2) for y, v in o['what was special about 2008']['size of the forecast over the usual size, at harvest for four months ahead'].items()})
    pd.concat(rows, ignore_index=True)[['land', 'before', 'gamma', 'group', 'place', 'season', 'V']].to_csv(RESULTS + 'discount_sales.csv.gz', index=False, float_format='%.8f', compression={'method': 'gzip', 'mtime': 0}); json.dump(J, open(RESULTS + 'versions_over_half.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
