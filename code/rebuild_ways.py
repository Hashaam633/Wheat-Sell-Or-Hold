"""
Helper (added in v1.22): from a table of model forecasts to the sales of the paper's ways of giving advice, in one call. Used by
the checks that change the forecasts (another training set, another processor setting) and must repeat every later step.
The steps are those of score_benchmark.py (ensemble, recalibration, masking, rounding to 5 decimals), point_risk.py (past errors),
decisions_v3.py (rule B) and safety_first.py (rule SF, main setting). With the stored forecasts the result equals the rows behind
Table 4 (checked by check()).
"""
import numpy as np
import pandas as pd

import decisions_v3 as DV
import point_risk as PR
import safety_first as SFm
import score_benchmark as SB
from paths import COMPILED, RESULTS

KEY = ['unique_id', 'season']


def quantiles(F, base='ens'):
    """F: log-ratio forecasts as returned by score_benchmark.load(). Returns {way: decision rows}."""
    G = SB.add_ensemble(F) if base == 'ens' else F
    G = G[(G.model == base) & (G.o >= pd.Period('2010-01', 'M'))].reset_index(drop=True)
    R = SB.recalibrate(G)
    E = G[G.unique_id.isin(DV.PRIMARY) & ~G.masked & G.y.notna()].copy()
    E['e'] = E.y - E['q0.50']; E['t'] = [o + int(h) for o, h in zip(E.o, E.h)]

    def rows(m):
        d = R[(R.model == m) & R.unique_id.isin(DV.PRIMARY) & ~R.masked & R.y.notna()]
        d = d[np.array([2013 <= o.year <= 2025 and 5 <= o.month <= 12 and h <= 13 - o.month for o, h in zip(d.o, d.h)])].copy()
        d[DV.QC] = d[DV.QC].round(5)
        return d.sort_values(['unique_id', 'o', 'h']).reset_index(drop=True)
    out = {'raw': rows(base), 'recal': rows(base + '+R')}
    for w, (q, *_) in PR.pr_quantiles(E[['model', 'unique_id', 'o', 'h', 't', 'e']], out['raw']).items():
        d = out['raw'].copy(); d[DV.QC] = q; out[w] = d
    return out


def sales(Q, price, pol, gamma=2):
    """Rows (way, unique_id, season, V_B, k_B, V_SF, k_SF, b) for median, raw, recal and the past-error ways."""
    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv'); cost = dict(zip(C.season, C.cost_market_with_rent_rs40kg))
    cases = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q.items()}
    spread, lam = DV.COSTS['base']; rows = []
    for (_, u, s) in sorted(cases['raw']):
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread; b = cost[s] / price[(u, pd.Period(f'{s}-05', 'M'))]
        R = cases['raw'][('raw', u, s)][0]
        dist = {w: {km: np.exp(DV.to100(q)) for km, q in cases[w][(w, u, s)][1].items()} for w in cases}
        dist['median'] = {km: np.exp(q[:, 9:10]) for km, q in cases['raw'][('raw', u, s)][1].items()}
        for w in dist:
            rows.append((w, u, s, *DV.decide(R, dist, gamma, r, lam, w, 'B', 8), *SFm.decide_sf(R, dist, r, lam, w, b, 0.10, 'roy'), b))
    X = pd.DataFrame(rows, columns=['way', 'unique_id', 'season', 'V_B', 'k_B', 'V_SF', 'k_SF', 'b'])
    X[['V_B', 'V_SF']] = X[['V_B', 'V_SF']].round(8)
    return X


def check(X):
    """The rows equal the stored ones behind Table 4."""
    W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz')
    for w in X.way.unique():
        a, b = X[X.way == w].set_index(KEY).sort_index(), W[W.way == w].set_index(KEY).sort_index()
        assert len(a) == len(b) == 60 and (a.k_B == b.k_B).all() and (a.k_SF == b.k_SF).all() and np.abs(a.V_B - b.V_B).max() < 2e-8, w
