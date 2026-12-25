"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 1, before any of the runs was made): how much do the
results depend on the two neural networks, DeepAR and the transformer?

The networks were trained again with gpu/retrain_deep_models.py: three versions (paper; no_average, without the Lahore-Multan average;
larger, the library's default size and training length) from five random starts each. In every run the stored forecasts of the two
networks are replaced by the new ones (in no_average also LightGBM and the forest by their refits without the average). The ensemble,
its recalibration, the past errors and the sales behind Table 4 are then rebuilt. Each version is also rebuilt once from the mean of
its five starts.

Input : results/deep_refits/<version>_seed<n>.csv.xz and run_info.json (the content of wheat_networks_results.zip)
Output: results/deep_refits.json, results/deep_refits_sales.csv
Usage : python code/deep_refits.py [folder]
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import point_risk as PR
import rebuild_ways as RW
import safety_first_log as SL
import score_benchmark as SB
from paths import COMPILED, RESULTS

QC, QL, KEY, ROW = DV.QC, DV.QL, ['unique_id', 'season'], ['model', 'unique_id', 'o', 'h']
NETS = ['deepar', 'tft']
WAYS = ['median', 'raw', 'recal', 'pr', 'pr36']
SPREAD, LAM = DV.COSTS['base']
PAIRS = {'recal - median': ('recal', 'median'), 'pr36 - recal': ('pr36', 'recal'), 'pr36 - median': ('pr36', 'median')}   # the third was added on December 25, 2026
LOWEST = 0.01                                    # lowest forecast price a refitted network may issue, as a share of the price of the origin month


def as_log_ratios(N, price):
    """Forecast prices to sorted log ratios to the price of the origin month, as in score_benchmark.load(). The networks forecast in rupees,
    so a low quantile can be zero or less, which no price can be: ratios below LOWEST are set to it (docs/analysis_spec_v1.24.md, part 6)."""
    N = N[N.unique_id.isin(DV.PRIMARY)].copy(); N['o'] = pd.PeriodIndex(N.origin, freq='M')
    p0 = np.array([price[(u, o)] for u, o in zip(N.unique_id, N.o)])
    N[QC] = np.sort(np.log(np.maximum(N[QC].to_numpy(float) / p0[:, None], LOWEST)), axis=1)
    return N[ROW + QC]


def replace(F, N):
    """The forecasts F with the rows of N's models taken from N; every row must have a replacement."""
    m = F.model.isin(N.model.unique()); old = F[m]
    new = old[ROW + ['y', 'masked']].merge(N, on=ROW, how='left')
    assert len(new) == len(old) and new[QC].notna().all().all(), new[new[QC].isna().any(axis=1)][ROW].head()
    return pd.concat([F[~m], new[F.columns]], ignore_index=True)


def shared_fallback(Q, price, pol):
    """Rule SF when all ways share one fallback in months without a safe option: the highest value at the median forecast."""
    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv'); cost = dict(zip(C.season, C.cost_market_with_rent_rs40kg)); rows = []
    cases = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q.items()}
    for (_, u, s) in sorted(cases['raw']):
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; b = cost[s] / price[(u, pd.Period(f'{s}-05', 'M'))]
        R = cases['raw'][('raw', u, s)][0]
        dist = {w: {km: np.exp(DV.to100(q)) for km, q in cases[w][(w, u, s)][1].items()} for w in cases}
        dist['median'] = {km: np.exp(q[:, 9:10]) for km, q in cases['raw'][('raw', u, s)][1].items()}
        rows += [(w, u, s, *SL.decide_sf_log(R, dist, dist['median'], r, LAM, w, b, 0.10, 'median')[:2]) for w in dist]
    X = pd.DataFrame(rows, columns=['way', 'unique_id', 'season', 'V_shared', 'k_shared']); X['V_shared'] = X.V_shared.round(8)
    return X


def sales(G, price, pol):
    Q = RW.quantiles(G)
    return RW.sales(Q, price, pol).merge(shared_fallback(Q, price, pol), on=['way'] + KEY, validate='one_to_one')


def pair(X, a, b, stat):
    """Season means of way a minus way b in points of the May price: mean value, or certainty equivalent at gamma 2."""
    f = (lambda v: 100 * v.mean()) if stat == 'mean' else (lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), 2).mean(), 2))
    x = X[X.way == a].groupby('season').V_B.apply(f) - X[X.way == b].groupby('season').V_B.apply(f)
    d = PT.describe(x.where(x.abs() > 1e-6, 0.0).to_numpy(), list(x.index), 1.0)
    return {k: d[k] for k in ('mean', 'ci90', 'p_greater', 'positive', 'negative', 'zero')}


def score(q, y, single=False):
    q = np.repeat(q[:, 9:10], 19, axis=1) if single else q
    e = y[:, None] - q
    return float((2 * np.maximum(QL * e, (QL - 1) * e)).mean())


def forecast_scores(G, rows):
    """Quantile scores on the evaluation rows of Table 2 (primary panel) and the coverage of the networks' 80 percent interval."""
    A = SB.add_ensemble(G); A = A[A.o >= pd.Period('2010-01', 'M')]
    pick = lambda d, m: rows.merge(d[d.model == m], on=['unique_id', 'o', 'h'], how='left', validate='one_to_one')
    out = {}
    for m in NETS:
        d = pick(A, m); q, y = d[QC].to_numpy(), d.y.to_numpy(); assert np.isfinite(q).all()
        out[m] = score(q, y); out[m + ' coverage'] = float(((y >= q[:, 1]) & (y <= q[:, 17])).mean())
    ens = A[A.model == 'ens'].reset_index(drop=True); R = SB.recalibrate(ens)
    raw, rec = pick(R, 'ens'), pick(R, 'ens+R'); y = raw.y.to_numpy(); assert len(raw) == len(rec) == len(rows)
    out['median'], out['raw'], out['recal'] = score(raw[QC].to_numpy(), y, True), score(raw[QC].to_numpy(), y), score(rec[QC].to_numpy(), y)
    E = ens[~ens.masked & ens.y.notna()].copy(); E['e'] = E.y - E['q0.50']; E['t'] = [o + int(h) for o, h in zip(E.o, E.h)]
    for w, (q, *_) in PR.pr_quantiles(E[['model', 'unique_id', 'o', 'h', 't', 'e']], raw).items():
        out[w] = score(q, y)
    return out


def describe(G, X, W, price, pol, rows):
    """Everything the specification asks for, for one set of forecasts G and its sales X."""
    k = lambda D, w, c: D[D.way == w].set_index(KEY)[c].sort_index()
    out = {}
    for lab, (a, b) in PAIRS.items():
        ka, kb = k(X, a, 'k_B'), k(X, b, 'k_B')
        out[lab] = dict(same_month=int((ka == kb).sum()), later=int((ka > kb).sum()), earlier=int((ka < kb).sum()), mean=pair(X, a, b, 'mean'), ce=pair(X, a, b, 'ce'))
    out['sale months that differ from Table 4'] = {w: int((k(X, w, 'k_B') != k(W, w, 'k_B')).sum()) for w in WAYS}
    out['below cost, own fallback'] = {w: int((k(X, w, 'V_SF') < k(X, w, 'b') - 1e-12).sum()) for w in WAYS}
    out['below cost, shared fallback'] = {w: int((k(X, w, 'V_shared') < k(X, w, 'b') - 1e-12).sum()) for w in WAYS}
    out['scores'] = forecast_scores(G, rows)
    alone = {}
    for m in NETS:
        Y = RW.sales(RW.quantiles(G, base=m), price, pol)
        alone[m] = dict(same_month=int((k(Y, 'recal', 'k_B') == k(Y, 'median', 'k_B')).sum()), mean=pair(Y, 'recal', 'median', 'mean'), ce=pair(Y, 'recal', 'median', 'ce'))
    out['network by itself, recal - median'] = alone
    # added on December 25, 2026, when the results above were known (docs/analysis_spec_v1.25.md, part 1): what 2025 contributes
    v = X.pivot_table(index=KEY, columns='way', values='V_B').reset_index(); diff = lambda a, b: (100 * (v[a] - v[b])).pipe(lambda z: z.where(z.abs() > 1e-6, 0.0))
    out['by season'] = {lab: {int(s): float(x) for s, x in diff(a, b).groupby(v.season).mean().items()} for lab, (a, b) in PAIRS.items()}
    d = diff('pr36', 'recal'); part = d / v.groupby('season').unique_id.transform('count') / v.season.nunique(); by = d.groupby(v.season).mean(); two = (v.season == 2025) & v.unique_id.isin(['wfp_wheat_Lahore', 'wfp_wheat_Multan'])
    late = X[(X.season == 2025) & X.way.isin(['median', 'recal', 'pr36'])]
    out['pr36 - recal and 2025'] = {'without 2025': float(by.drop(2025).mean()), 'from Lahore and Multan 2025': float(part[two].sum()),
                                    'months of storage in 2025': {w: {u.split('_')[-1]: int(q) for u, q in zip(g.unique_id, g.k_B)} for w, g in late.groupby('way')}}
    return out


def evaluation_keys():
    """The 8,586 forecasts of the primary panel that Table 2 scores."""
    S = pd.read_csv(RESULTS + 'scored_rows.csv.gz', usecols=ROW); S = S[(S.model == 'ens') & S.unique_id.isin(DV.PRIMARY)]
    S['o'] = pd.PeriodIndex(S.o, freq='M')
    return S[['unique_id', 'o', 'h']].sort_values(['unique_id', 'o', 'h']).reset_index(drop=True)


def stored():
    """The stored forecasts (primary panel), the prices, the policy rate, the rows behind Table 4 and the scored rows."""
    _, price, pol = DV.load(); F = SB.load(); F = F[F.unique_id.isin(DV.PRIMARY) & F.model.isin(SB.TRAINED)].reset_index(drop=True)
    return F, price, pol, pd.read_csv(RESULTS + 'risk_information_rows.csv.gz'), evaluation_keys()


def summary(runs):
    """Ranges over the single runs, by version and over all."""
    out = {}
    for v in sorted({r.split('_seed')[0] for r in runs if '_seed' in r}) + ['all']:
        D = [d for r, d in runs.items() if '_seed' in r and (v == 'all' or r.split('_seed')[0] == v)]
        rng = lambda f: [min(map(f, D)), max(map(f, D))]
        o = {'runs': len(D)}
        for lab in PAIRS:
            ci = [d[lab]['mean']['ci90'] for d in D]
            o[lab] = {'mean': rng(lambda d: d[lab]['mean']['mean']), 'ce': rng(lambda d: d[lab]['ce']['mean']), 'same_month': rng(lambda d: d[lab]['same_month']),
                      'interval contains zero': sum(a <= 0 <= b for a, b in ci), 'interval above zero': sum(a > 0 for a, _ in ci), 'interval below zero': sum(b < 0 for _, b in ci)}
        for lab in ('sale months that differ from Table 4', 'below cost, own fallback', 'below cost, shared fallback'):
            o[lab] = {w: rng(lambda d: d[lab][w]) for w in WAYS}
        o['scores'] = {s: rng(lambda d: d['scores'][s]) for s in D[0]['scores']}
        o['network by itself, recal - median'] = {m: rng(lambda d: d['network by itself, recal - median'][m]['mean']['mean']) for m in NETS}
        o['pr36 - recal and 2025'] = {s: rng(lambda d: d['pr36 - recal and 2025'][s]) for s in ('without 2025', 'from Lahore and Multan 2025')}
        w25 = [d['pr36 - recal and 2025']['months of storage in 2025'] for d in D]                    # runs in which a way held the grain after May 2025
        o['runs that wait in 2025'] = {w: {c: sum(x[w][c] > 0 for x in w25) for c in w25[0][w]} for w in w25[0]}
        out[v] = o
    return out


def main(folder=None):
    folder = folder or RESULTS + 'deep_refits'
    files = {re.sub(r'\.csv(\.\w+)?$', '', os.path.basename(p)): p for p in sorted(glob.glob(os.path.join(folder, '*_seed?.csv*')))}
    if not files:
        print(f'no runs in {folder}: nothing to do'); return None
    F, price, pol, W, rows = stored()
    X0 = sales(F, price, pol); RW.check(X0.drop(columns=['V_shared', 'k_shared']))
    A = pd.read_csv(RESULTS + 'safety_first_audit_rows.csv'); A = A[(A.setting == 'main') & (A.fallback == 'median')]
    for w in WAYS:
        a, b = X0[X0.way == w].set_index(KEY).sort_index(), A[A.way == w].set_index(KEY).sort_index()
        assert (a.k_shared == b.k).all() and np.abs(a.V_shared - b.V).max() < 2e-8, w
    print('the stored forecasts reproduce Table 4 and the shared fallback', flush=True)
    noavg = as_log_ratios(pd.read_csv(RESULTS + 'no_average_forecasts.csv.gz'), price)
    R = {n: as_log_ratios(pd.read_csv(p), price) for n, p in files.items()}
    years = {n: sorted({o.year if o.month >= 4 else o.year - 1 for o in d.o}) for n, d in R.items()}
    full = {n: d for n, d in R.items() if years[n] == list(range(2010, 2027))}
    for v in sorted({n.split('_seed')[0] for n in full}):                     # the mean of the five starts
        d = [x for n, x in full.items() if n.split('_seed')[0] == v]
        if len(d) == 5:
            full[f'{v}_mean of five'] = pd.concat(d).groupby(ROW, as_index=False)[QC].mean()
    J = {'incomplete runs': sorted(set(R) - set(full)), 'stored': describe(F, X0, W, price, pol, rows), 'runs': {}}; S = [X0.assign(run='stored')]
    for n, N in full.items():
        G = replace(F, N)
        if n.startswith('no_average'):
            G = replace(G, noavg)
        X = sales(G, price, pol); S.append(X.assign(run=n)); J['runs'][n] = d = describe(G, X, W, price, pol, rows)
        h, e = d['recal - median'], d['pr36 - recal']
        print(f"{n}: H1 {h['mean']['mean']:+.2f} ({h['mean']['ci90'][0]:+.2f} to {h['mean']['ci90'][1]:+.2f}), {h['same_month']} same; recent - distribution {e['mean']['mean']:+.2f} "
              f"({e['mean']['ci90'][0]:+.2f} to {e['mean']['ci90'][1]:+.2f}); below cost {[d['below cost, own fallback'][w] for w in ('median', 'recal', 'pr36')]}, shared {[d['below cost, shared fallback'][w] for w in ('median', 'recal', 'pr36')]}; "
              f"DeepAR {d['scores']['deepar']:.4f} (coverage {d['scores']['deepar coverage']:.2f}), TFT {d['scores']['tft']:.4f}, ensemble {d['scores']['recal']:.4f}", flush=True)
    if any('_seed' in n for n in full):
        J['summary'] = summary(J['runs'])
    p = os.path.join(folder, 'run_info.json')
    if os.path.exists(p):
        I = json.load(open(p, encoding='utf-8')); last = I['sessions'][-1]
        J['computer'] = {k: last.get(k) for k in ('system', 'processor', 'device', 'device_name', 'cuda', 'packages')}; J['errors'] = I['errors']
        J['hours of computing'] = sum(r['seconds'] for r in I['refits'].values()) / 3600
    return J, pd.concat(S, ignore_index=True)


if __name__ == '__main__':
    res = main(sys.argv[1] if len(sys.argv) > 1 else None)
    if res:
        J, S = res
        json.dump(J, open(RESULTS + 'deep_refits.json', 'w'), indent=1)
        S[['run', 'way'] + KEY + ['k_B', 'V_B', 'k_SF', 'V_SF', 'k_shared', 'V_shared', 'b']].to_csv(RESULTS + 'deep_refits_sales.csv', index=False, float_format='%.8f')
