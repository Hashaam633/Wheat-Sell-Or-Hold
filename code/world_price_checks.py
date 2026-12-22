"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 6, before it was run): how much of M5's advantage over SARIMA
rests on two harvests, and how sure is the size of its pull toward the world price?

1 Concentration  the share of the summed season differences (H6) that comes from 2022 and 2025, and the mean without them.
2 Placebos       the rank of the real world-price series among the timing placebos of placebo_world_price.py, for all shifts and for
                 whole-year shifts, which keep the calendar months in place.
3 Pull           at every yearly refit the coefficient beta is drawn again from the data known then: blocks of 24 consecutive origin months
                 (all horizons together) sampled with replacement to the original length; the gap's mean and the month means stay as
                 estimated. M5 is rebuilt with each draw (floor included) and sold by rule B at gamma 2: sale months and gains by season,
                 and the H6 statistic. 500 draws, seed 2026.
Outputs: results/world_price_checks.json, results/pull_bootstrap.csv
"""
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import decisions_v3 as DV
from paths import RESULTS

G, DRAWS, BLOCK = 2, 500, 24
SPREAD, LAM = DV.COSTS['base']
PRIMARY = DV.PRIMARY


def ce(v):
    return 100 * (DV.u_inv(DV.u(np.asarray(v, float), G).mean(), G) - 1)


def main():
    J = {}
    S = pd.read_csv(RESULTS + 'season_table.csv'); h6 = S[(S.tier == 'primary') & (S.contrast == 'H6')].set_index('season').diff_pp; two = h6.loc[[2022, 2025]].sum()
    J['concentration'] = dict(mean=float(h6.mean()), two_year_share_pct=100 * float(two / h6.sum()), mean_without=float(h6.drop([2022, 2025]).mean()), by_season={int(s): float(v) for s, v in h6.items()})
    P = pd.read_csv(RESULTS + 'placebo_world_price.csv'); J['placebos'] = {}
    for fam, d in P.groupby('family'):
        for lab, x in (('all shifts', d), ('whole years', d[d.shift_months % 12 == 0])):
            J['placebos'][f'{fam}|{lab}'] = dict(n=len(x), rank_of_real=int(1 + (x.h6_stat >= J['concentration']['mean']).sum()), largest_placebo=float(x.h6_stat.max()), placebo_median=float(x.h6_stat.median()), share_positive=100 * float((x.h6_stat > 0).mean()),
                                                    p=float((1 + (x.h6_stat >= J['concentration']['mean']).sum()) / (1 + len(x))), largest_2022=float(x.d2022.max()), largest_2025=float(x.d2025.max()))

    _, price, pol = DV.load()
    LF = pd.read_csv(RESULTS + 'local_forecasts.csv.gz'); LF = LF[(LF.model == 'sarima') & LF.unique_id.isin(PRIMARY)].copy(); LF['o'] = pd.PeriodIndex(LF.origin, freq='M')
    stored = pd.read_csv(RESULTS + 'm5_beta.csv').set_index(['unique_id', 'cutoff']).beta
    B = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz'); B = B[(B.costs == 'base') & (B.rule == 'B') & (B.kbar == 8) & (B.form == 'prob') & (B.gamma == G) & B.unique_id.isin(PRIMARY)].set_index(['model', 'unique_id', 'season'])
    rng = np.random.default_rng(2026); rows = []
    for u in PRIMARY:
        s = BL.LOGP[u]; gap = (s - BL.LW1.reindex(s.index)).dropna()
        for y in range(2013, 2026):
            cut = pd.Period(f'{y}-04', 'M')
            if ('m5', u, y) not in B.index:
                continue
            tr = s.loc[:cut]; ex = {}
            for h in range(1, BL.H + 1):
                c = BL.changes(tr, h); c = c[c.index + h <= cut]; ex[h] = (c - c.groupby(c.index.month).transform('mean')) / h
            T = pd.DataFrame(ex); g = gap.reindex(T.index); T = T[g.notna()]; g = g[g.notna()]; gbar = gap.loc[:cut].mean(); d = (g - gbar).to_numpy(); M = T.to_numpy(); ok = ~np.isnan(M); num = np.where(ok, M, 0).sum(1) * d; den = ok.sum(1) * d ** 2
            beta = num.sum() / den.sum(); assert abs(beta - stored[(u, str(cut))]) < 1e-8, (u, cut, beta, stored[(u, str(cut))])
            n = len(d); k = int(np.ceil(n / BLOCK)); st = rng.integers(0, n - BLOCK + 1, (DRAWS, k)); idx = (st[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n]
            draws = num[idx].sum(1) / den[idx].sum(1)
            rat = [np.exp(tr[o]) / BL.floor_state(o)[0] for o in tr.index if BL.floor_state(o)[1] == 1.0 and not np.isnan(BL.floor_state(o)[0])]; f = np.percentile(rat, 5) if len(rat) > 12 else 0.95
            may = pd.Period(f'{y}-05', 'M'); R = np.array([price[(u, may + j)] for j in range(9)]) / price[(u, may)]; r = pol.get(may) + SPREAD; q0 = {}
            for km in range(8):
                z = LF[(LF.unique_id == u) & (LF.o == may + km)].sort_values('h'); q0[km] = np.sort(np.log(z[BL_QC].to_numpy(float)) - s[may + km], axis=1)[: 8 - km]
            fl = {km: [BL.floor_for(may + km, may + km + i + 1) for i in range(8 - km)] for km in range(8)}

            def sell(b):
                dist = {}
                for km in range(8):
                    o = may + km; Q = q0[km] + (np.arange(1, 9 - km) * b * (gap.get(o, gbar) - gbar))[:, None]
                    Q = np.vstack([BL._mix_floor(Q[i], np.log(f * F) - s[o], q) if (q > 0 and not np.isnan(F)) else Q[i] for i, (F, q) in enumerate(fl[km])]); dist[km] = np.exp(DV.to100(np.round(np.sort(Q, axis=1), 5)))
                return DV.decide(R, {'prob': dist}, G, r, LAM, 'prob', 'B', 8)
            V, kk = sell(beta); b0 = B.loc[('m5', u, y)]; same = kk == b0.k
            rows.append((u, y, -1, beta, kk, V, B.loc[('sarima', u, y)].V, same)); cache = {}
            for i, b in enumerate(draws):
                key = round(b, 5)
                if key not in cache:
                    cache[key] = sell(key)
                rows.append((u, y, i, b, cache[key][1], cache[key][0], B.loc[('sarima', u, y)].V, True))
    X = pd.DataFrame(rows, columns=['unique_id', 'season', 'draw', 'beta', 'k', 'V', 'V_sarima', 'matches_stored']); X.to_csv(RESULTS + 'pull_bootstrap.csv', index=False, float_format='%.6f')
    pt = X[X.draw == -1]; assert pt.matches_stored.all(), pt[~pt.matches_stored]
    stat = lambda d: d.groupby('season')[['V', 'V_sarima']].apply(lambda z: ce(z.V) - ce(z.V_sarima))
    h = X[X.draw >= 0].groupby('draw').apply(stat, include_groups=False)
    J['pull'] = {'draws': DRAWS, 'block_months': BLOCK, 'h6_point': float(stat(pt).mean()), 'h6_p5': float(h.mean(axis=1).quantile(0.05)), 'h6_p50': float(h.mean(axis=1).median()), 'h6_p95': float(h.mean(axis=1).quantile(0.95)), 'share_h6_positive_pct': 100 * float((h.mean(axis=1) > 0).mean()), 'by_season': {}}
    for y in range(2013, 2026):
        d = X[(X.season == y) & (X.draw >= 0)]; p = pt[pt.season == y].set_index('unique_id')
        J['pull']['by_season'][y] = dict(gain_point=float(stat(pt)[y]), gain_p5=float(h[y].quantile(0.05)), gain_median=float(h[y].median()), gain_p95=float(h[y].quantile(0.95)), same_month_as_point_pct=100 * float((d.k.to_numpy() == p.k.reindex(d.unique_id).to_numpy()).mean()), beta_p5=float(d.beta.quantile(0.05)), beta_p95=float(d.beta.quantile(0.95)), share_beta_negative_pct=100 * float((d.beta < 0).mean()))
    json.dump(J, open(RESULTS + 'world_price_checks.json', 'w'), indent=1)
    print(json.dumps(J['concentration'])); print(pd.DataFrame(J['placebos']).T.round(3).to_string()); print({k: v for k, v in J['pull'].items() if k != 'by_season'}); print(pd.DataFrame(J['pull']['by_season']).T.round(2).to_string())


BL_QC = [f'q{q:.2f}' for q in BL.QL]
if __name__ == '__main__':
    main()
