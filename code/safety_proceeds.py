"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 6): protection and proceeds under the safety-first rule.

M = the median treated as certain, D = the recalibrated distribution, R = the median plus the errors of the last 36 months. Two fallbacks for
months in which no option is safe: each way's own (the option with the lowest chance of a sale below the cost of production) and one
shared by all ways (the option with the highest value at the median forecast). All 60 market-seasons, and the 55 without 2025.
For each: sales below cost, shortfall averaged over all sales and over the sales that fell short, and the value minus M's: in rupees with
market-seasons weighted equally (as in Table 4) and, with seasons weighted equally, in rupees (since v1.24 with the interval that inverts the
sign-flip test, docs/analysis_spec_v1.24.md, part 2) and in points of the May price.
Input : results/safety_first_audit_rows.csv (safety_first_audit.py, setting 'main')
Output: results/safety_proceeds.json, results/safety_cases.csv (every market-season with a sale below cost)
"""
import json

import numpy as np
import pandas as pd

import paired_tests as PT
from paths import RESULTS

KEY = ['season', 'unique_id']
M, D, R = 'median', 'recal', 'pr36'
WAYS = [M, D, R]
FALLBACKS = {'own': 'roy', 'shared': 'median'}
MONTH = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']


def load():
    s = pd.read_csv(RESULTS + 'safety_first_audit_rows.csv'); s = s[s.setting == 'main']; out = {}
    for lab, f in FALLBACKS.items():
        a = s[(s.fallback == f) & s.way.isin(WAYS)]
        t = {c: a.pivot(index=KEY, columns='way', values=c).sort_index()[WAYS] for c in ('V', 'k', 'b', 'p_may')}
        assert len(t['V']) == 60 and all(x.notna().all().all() for x in t.values()) and (t['b'].nunique(axis=1) == 1).all() and (t['p_may'].nunique(axis=1) == 1).all()
        t['p'], t['b'] = t['p_may'][M], t['b'][M]; t['below'] = t['V'].lt(t['b'] - 1e-12, axis=0); out[lab] = t
    return out


def seasons_mean(x):
    return x.groupby(level=0).mean()


def panel(t, keep):
    """One fallback and one set of seasons."""
    V, p, b, below = t['V'][keep], t['p'][keep], t['b'][keep], t['below'][keep]
    gap = (-V.sub(b, axis=0)).clip(lower=0).mul(p, axis=0)                      # shortfall in rupees per 40 kg
    o = {'market_seasons': int(keep.sum()), 'ways': {}}
    for w in WAYS:
        o['ways'][w] = {'below': int(below[w].sum()), 'shortfall_all': float(gap[w].mean()), 'shortfall_failed': float(gap[w][below[w]].mean()) if below[w].any() else None,
                        'largest_shortfall': float(gap[w].max()), 'below_share_equal_seasons_pct': float(100 * seasons_mean(below[w].astype(float)).mean())}
    for lab, a, c in (('d_minus_m', D, M), ('r_minus_m', R, M), ('r_minus_d', R, D)):
        rs, pts = (V[a] - V[c]) * p, 100 * (V[a] - V[c]); y = seasons_mean(pts); y = y.where(y.abs() > 1e-6, 0.0); d = PT.describe(y.to_numpy(), list(y.index), 1.0)
        z = seasons_mean(rs); z = z.where(z.abs() > 1e-4, 0.0); e = PT.describe(z.to_numpy(), list(z.index), 1.0)                     # in rupees (v1.24)
        dk = t['k'][a][keep] != t['k'][c][keep]
        o[lab] = {'rupees': float(rs.mean()), 'rupees_equal_seasons': float(seasons_mean(rs).mean()), 'rupees_ci90': e['ci90'], 'points_equal_seasons': d['mean'], 'points_ci90': d['ci90'], 'p_greater': d['p_greater'],
                  'different_months': int(dk.sum()), 'better': int((pts[dk] > 1e-6).sum()), 'worse': int((pts[dk] < -1e-6).sum())}
    q = seasons_mean(below[M].astype(float)) - seasons_mean(below[D].astype(float)); n = int((q.abs() > 1e-12).sum())
    o['seasons_in_which_the_share_below_cost_differs'] = n; o['smallest_possible_p'] = 0.5 ** n
    return o


def main():
    T = load(); J = {}; idx = T['own']['V'].index; no25 = pd.Series(idx.get_level_values(0) != 2025, index=idx); every = pd.Series(True, index=idx)
    for f, t in T.items():
        J[f] = {'all': panel(t, every), 'without 2025': panel(t, no25)}
        assert (t['below'][D] == t['below'][R]).all()                              # the two descriptions of risk fail in the same market-seasons
    own, sh = T['own'], T['shared']; assert own['V'][M].equals(sh['V'][M])          # a single number uses the same fallback in both
    avoided = {f: t['below'][M] & ~t['below'][D] for f, t in T.items()}; new = {f: int((~t['below'][M] & t['below'][D]).sum()) for f, t in T.items()}
    y25 = pd.Series(idx.get_level_values(0) == 2025, index=idx)
    J['avoided'] = {'own': int(avoided['own'].sum()), 'shared': int(avoided['shared'].sum()), 'new shortfalls': new,
                    'also with the shared fallback': {'before 2025': int((avoided['own'] & avoided['shared'] & ~y25).sum()), '2025': int((avoided['own'] & avoided['shared'] & y25).sum())},
                    'only with the own fallback': {'before 2025': int((avoided['own'] & ~avoided['shared'] & ~y25).sum()), '2025': int((avoided['own'] & ~avoided['shared'] & y25).sum())}}
    rows = []
    for i in idx[own['below'].any(axis=1) | sh['below'].any(axis=1)]:
        row = dict(season=i[0], market=i[1].split('_')[-1], may_price=own['p'][i], cost=own['b'][i] * own['p'][i])
        for lab, t, w in (('median', own, M), ('distribution_own', own, D), ('recent_own', own, R), ('distribution_shared', sh, D), ('recent_shared', sh, R)):
            v = float(t['V'].loc[i, w] * own['p'][i]); row[f'{lab}_month'] = MONTH[int(t['k'].loc[i, w])]; row[f'{lab}_value'] = v; row[f'{lab}_shortfall'] = max(row['cost'] - v, 0.0); row[f'{lab}_shortfall_pct_of_cost'] = 100 * row[f'{lab}_shortfall'] / row['cost']
        rows.append(row)
    C = pd.DataFrame(rows); C.to_csv(RESULTS + 'safety_cases.csv', index=False, float_format='%.4f'); json.dump(J, open(RESULTS + 'safety_proceeds.json', 'w'), indent=1)
    for f in FALLBACKS:
        for s in ('all', 'without 2025'):
            o = J[f][s]; print(f, s, o['market_seasons'], {w: (v['below'], round(v['shortfall_all'], 1), None if v['shortfall_failed'] is None else round(v['shortfall_failed'], 1)) for w, v in o['ways'].items()}, 'seasons that differ', o['seasons_in_which_the_share_below_cost_differs'], o['smallest_possible_p'])
            print('    ', {k: (round(o[k]['rupees'], 2), round(o[k]['rupees_equal_seasons'], 2), [round(v, 1) for v in o[k]['rupees_ci90']], f"{o[k]['points_equal_seasons']:+.2f} ({o[k]['points_ci90'][0]:+.2f} to {o[k]['points_ci90'][1]:+.2f})", o[k]['different_months'], o[k]['better'], o[k]['worse']) for k in ('d_minus_m', 'r_minus_m', 'r_minus_d')})
    print(J['avoided']); print(C.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
