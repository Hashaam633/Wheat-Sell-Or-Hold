"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 4, before it was run): which side and which lead the
forecast intervals miss, whether extreme tails reach any decision, and what the windows of the pretrained models contain.

Coverage uses the evaluation rows of Table 2 (primary panel, origins from April 2013, rows shared by every model). Recent errors
(pr36) and all past errors (pr) are built on the same rows as in point_risk.py.
Tails: the paper extends the outer quantiles linearly beyond the 5 and 95 percent levels (decisions_v3.to100); the alternative
holds them flat at those levels.
Added in v1.27 (docs/analysis_spec_v1.27.md, part 4): forecast levels at or below zero, which have no logarithm. DeepAR forecasts in rupees and
can issue them. The script stops if one of them belongs to a forecast that is scored or enters a decision.
Outputs: results/forecast_audit.json, results/coverage_by_side_and_lead.csv, results/nonpositive_payoffs.csv,
results/flat_tails.csv, results/pretrained_windows.csv
"""
import glob
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import point_risk as PR
import score_benchmark as SB
from paths import RESULTS

QC, QL = DV.QC, DV.QL
GROUPS = {'1-3': (1, 3), '4-6': (4, 6), '7-12': (7, 12), 'all': (1, 12)}
KEY = ['unique_id', 'season']
SPREAD, LAM = DV.COSTS['base']


def evaluation_rows():
    F = SB.load(); F = SB.add_ensemble(F); F = F[F.o >= pd.Period('2010-01', 'M')]; F = SB.recalibrate(F)
    F = F[~F.masked & F.y.notna() & (F.o >= pd.Period('2013-04', 'M'))].copy()
    allm = SB.TRAINED + ['ens'] + list(SB.FOUNDATION) + ['rw']; key = ['unique_id', 'o', 'h']
    n = F[F.model.isin(allm)].groupby(key).model.nunique().rename('n').reset_index()
    F = F.merge(n, on=key, how='left'); return F[F.n == len(allm)].drop(columns='n')


def misses(d):
    y = d.y.to_numpy(); lo, hi = d['q0.10'].to_numpy(), d['q0.90'].to_numpy()
    return dict(n=len(d), targets=int(pd.Series([str(o + int(h)) for o, h in zip(d.o, d.h)]).nunique()), below_pct=100 * float((y < lo).mean()), above_pct=100 * float((y > hi).mean()), inside_pct=100 * float(((y >= lo) & (y <= hi)).mean()))


def flat100(q):
    q = np.sort(np.atleast_2d(q), axis=1)
    return np.vstack([np.interp(DV.TAU, QL, row) for row in q])              # np.interp holds the end values


def levels_at_or_below_zero():
    """In the stored forecasts of the paper, and in the refits of the networks (there every level below 1 percent of the price of the origin
    month is set to it, deep_refits.as_log_ratios)."""
    out = {'forecasts': 0, 'affected': []}
    _, price, _ = DV.load(); F = SB.load(); known = {(m, u, str(o), h) for m, u, o, h in F[~F.masked & F.y.notna()][['model', 'unique_id', 'o', 'h']].itertuples(index=False)}
    for f in ('local_forecasts.csv.gz', 'colab_forecasts.csv.gz'):
        X = pd.read_csv(RESULTS + f); out['forecasts'] += len(X); low = X[QC].to_numpy() <= 0
        for r, n in zip(X[low.any(axis=1)].itertuples(index=False), low[low.any(axis=1)].sum(axis=1)):
            out['affected'].append(dict(model=r.model, series=r.unique_id, origin=r.origin, lead=int(r.h), levels=int(n), outcome_known=(r.model, r.unique_id, r.origin, r.h) in known))
    assert not any(a['outcome_known'] for a in out['affected']), out                     # none is scored, is a past error, or enters a decision
    n = low = 0
    for f in sorted(glob.glob(RESULTS + 'deep_refits/*_seed?.csv.xz')):
        X = pd.read_csv(f); X = X[X.unique_id.isin(DV.PRIMARY)]; p0 = np.array([price[(u, pd.Period(o, 'M'))] for u, o in zip(X.unique_id, X.origin)])
        n += len(X); low += int((X[QC].to_numpy() / p0[:, None] < 0.01).any(axis=1).sum())
    return {**out, 'refits of the networks': {'forecasts': n, 'with a level below 1 percent of the price': low}}


def season_diff(X, a, b, stat):
    f = (lambda v: 100 * v.mean()) if stat == 'mean' else (lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), 2).mean(), 2))
    x = X[X.way == a].groupby('season').V.apply(f) - X[X.way == b].groupby('season').V.apply(f)
    return x.where(x.abs() > 1e-6, 0.0)


def main():
    J = {'levels at or below zero': levels_at_or_below_zero()}
    F = evaluation_rows(); P = F[F.unique_id.isin(DV.PRIMARY)]
    S = pd.read_csv(RESULTS + 'scores_by_tier_regime.csv'); S = S[(S.tier == 'primary') & (S.regime == 'All')].set_index('model')
    # ---- 1. misses by side and lead
    E = PR.past_errors(); E = E[E.model == 'ens']
    raw = P[P.model == 'ens'].reset_index(drop=True); sets = {m: P[P.model == m] for m in ('ens', 'ens+R', 'sarima', 'sarima+R', 'm5', 'm5+R')}
    for w, (q, *_) in PR.pr_quantiles(E, raw).items():
        d = raw.copy(); d[QC] = q; sets[w] = d
    for m in ('ens', 'ens+R', 'sarima', 'm5+R'):
        assert abs(misses(sets[m])['inside_pct'] / 100 - S.loc[m, 'cov80']) < 1e-6 and len(sets[m]) == S.loc[m, 'n'], m
    sw = pd.read_csv(RESULTS + 'decision_boundary_points.csv.gz'); sw = sw[(sw.model == 'ens+R') & (sw.gamma == 2) & sw.disagree]
    waits = sorted(int(h) for h in sw.h_best_point.unique())
    rows = []
    for m, d in sets.items():
        for g, (a, b) in GROUPS.items():
            rows.append(dict(model=m, leads=g, **misses(d[d.h.between(a, b)])))
        rows.append(dict(model=m, leads='switch leads ' + '/'.join(map(str, waits)), **misses(d[d.h.isin(waits)])))
    C = pd.DataFrame(rows); C.to_csv(RESULTS + 'coverage_by_side_and_lead.csv', index=False, float_format='%.4f')
    # the eight forecasts behind the switches themselves
    D, price, pol = DV.load(); R1 = D[D.model == 'ens+R'].set_index(['unique_id', 'o', 'h']); eight = []
    for z in sw.itertuples():
        o = pd.Period(f'{z.season}-05', 'M') + int(z.km); h = int(z.h_best_point); q = R1.loc[(z.unique_id, o, h)]; y = np.log(price[(z.unique_id, o + h)] / price[(z.unique_id, o)])
        eight.append(dict(market=z.unique_id.split('_')[-1], season=int(z.season), origin=str(o), lead=h, q10=float(q['q0.10']), median=float(q['q0.50']), q90=float(q['q0.90']), outcome=float(y), side='below' if y < q['q0.10'] else 'above' if y > q['q0.90'] else 'inside'))
    J['switch_forecasts'] = eight; J['switch_leads'] = waits

    # ---- 2. net payoffs at or below zero
    allcases = DV.build_cases(D, price); bad, total = [], 0
    B = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz'); B = B[(B.costs == 'base') & (B.rule == 'B') & (B.kbar == 8) & (B.form == 'prob') & (B.gamma == 2)].set_index(['model', 'unique_id', 'season']).k
    for (m, u, s), (R, Fq) in allcases.items():
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD
        for km, q in Fq.items():
            d = np.exp(DV.to100(q))
            for h in range(1, 9 - km):
                total += 1; v = DV.value(R[km] * d[h - 1], km + h, r, LAM)
                if v.min() <= 0:
                    live = km <= B.get((m, u, s), 8)
                    bad.append(dict(model=m, series=u, season=s, origin_month_after_may=km, lead=h, levels_at_or_below_zero=int((v <= 0).sum()), on_the_selling_path=bool(live), primary=u in DV.PRIMARY))
    Z = pd.DataFrame(bad); Z.to_csv(RESULTS + 'nonpositive_payoffs.csv', index=False)
    J['nonpositive'] = dict(rows=total, affected=len(Z), by_model=Z.groupby('model').size().to_dict(), by_lead={int(k): int(v) for k, v in Z.groupby('lead').size().items()}, primary=int(Z.primary.sum()), on_path=int(Z.on_the_selling_path.sum()),
                            on_path_primary=int((Z.on_the_selling_path & Z.primary).sum()), ensemble=int(Z.model.isin(['ens', 'ens+R']).sum()))

    # ---- 3. flat instead of extended tails
    cases = {k: v for k, v in allcases.items() if k[1] in DV.PRIMARY and 2013 <= k[2] <= 2025}
    base = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']; out, V = [], []
    prd = D[(D.model == 'ens') & D.unique_id.isin(DV.PRIMARY)].reset_index(drop=True); q36 = prd.copy(); q36[QC] = PR.pr_quantiles(E, prd)['pr36'][0]
    prc = DV.build_cases(q36.assign(model='pr36'), price)
    for m in base + [b + '+R' for b in base] + ['pr36']:
        ch = 0
        for (u, s) in sorted({k[1:] for k in cases if k[0] == 'ens'}):
            R, Fq = (prc if m == 'pr36' else cases)[(m, u, s)]; r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD
            dist = {'ext': {km: np.exp(DV.to100(q)) for km, q in Fq.items()}, 'flat': {km: np.exp(flat100(q)) for km, q in Fq.items()}, 'median': {km: np.exp(q[:, 9:10]) for km, q in Fq.items()}}
            a, b_ = DV.decide(R, dist, 2, r, LAM, 'ext', 'B', 8), DV.decide(R, dist, 2, r, LAM, 'flat', 'B', 8); ch += a[1] != b_[1]
            if m in ('ens+R', 'pr36'):
                n = {'ens+R': 'recal', 'pr36': 'pr36'}[m]; V += [(n, u, s, round(b_[0], 8), b_[1]), (n + ' ext', u, s, round(a[0], 8), a[1])]
                if m == 'ens+R':
                    V.append(('median', u, s, *DV.decide(R, dist, 2, r, LAM, 'median', 'B', 8)))
        out.append(dict(model=m, changed_sale_months=int(ch), n=60))
    pd.DataFrame(out).to_csv(RESULTS + 'flat_tails.csv', index=False)
    X = pd.DataFrame(V, columns=['way', 'unique_id', 'season', 'V', 'k']); X['V'] = X.V.round(8)
    J['flat_tails'] = {'changed': {o['model']: o['changed_sale_months'] for o in out}}
    for lab, a, b in [('H1 extended', 'recal ext', 'median'), ('H1 flat', 'recal', 'median'), ('pr36 - recal extended', 'pr36 ext', 'recal ext'), ('pr36 - recal flat', 'pr36', 'recal')]:
        ka, kb = [X[X.way == w].set_index(KEY).k for w in (a, b)]
        J['flat_tails'][lab] = {'same_month': int((ka == kb).sum()), **{st: {k: v for k, v in PT.describe(season_diff(X, a, b, st).to_numpy(), list(range(2013, 2026)), 1.0).items() if k in ('mean', 'ci90', 'p_greater')} for st in ('mean', 'ce')}}
    T4 = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz').pivot(index=KEY, columns='way', values='V_B')                   # Table 4 of this run
    assert abs(J['flat_tails']['H1 extended']['mean']['mean'] - 100 * (T4['recal'] - T4['median']).groupby('season').mean().mean()) < 1e-4

    # ---- 4. pretrained models: families, variants, windows, on the rows of the primary panel
    fam = {'chronos_bolt_base': 'Chronos-Bolt', 'chronos2': 'Chronos-2', 'chronos2_worldcov': 'Chronos-2', 'timesfm25': 'TimesFM 2.5'}; rows = []
    win = {**SB.FOUNDATION}; common = max(win.values())
    for m, w in win.items():
        for lab, start in [('after its own release', w), ('common window', common)]:
            d = P[(P.model == m) & (P.o >= pd.Period(start, 'M'))].copy(); k = d.set_index(['unique_id', 'o', 'h']).index
            qs = {}
            for x in (m, 'sarima', 'ens', 'm5'):
                z = P[P.model == x].set_index(['unique_id', 'o', 'h']).loc[k]; j = np.arange(1, 18, 2)      # the nine deciles, as in decile_scores.py
                e = z.y.to_numpy()[:, None] - z[QC].to_numpy()[:, j]; qs[x] = float((2 * np.maximum(QL[j] * e, (QL[j] - 1) * e)).mean())
            rows.append(dict(model=m, family=fam[m], window=lab, first_origin=str(d.o.min()), last_origin=str(d.o.max()), origins=int(d.o.nunique()), target_months=int(pd.Series([str(o + int(h)) for o, h in zip(d.o, d.h)]).nunique()), rows=len(d),
                             leads_1_3=int(d.h.between(1, 3).sum()), leads_4_6=int(d.h.between(4, 6).sum()), leads_7_12=int(d.h.between(7, 12).sum()), qs=qs[m], qs_sarima=qs['sarima'], qs_ensemble=qs['ens'], qs_m5=qs['m5']))
    W = pd.DataFrame(rows); W.to_csv(RESULTS + 'pretrained_windows.csv', index=False, float_format='%.5f')
    J['pretrained'] = {'families': len(set(fam.values())), 'variants': len(fam), 'distinct_windows': len(set(win.values()))}
    json.dump(J, open(RESULTS + 'forecast_audit.json', 'w'), indent=1)
    print(C[C.model.isin(['ens', 'ens+R', 'pr36', 'sarima+R', 'm5+R'])].round(1).to_string(index=False)); print(pd.DataFrame(eight).round(3).to_string(index=False))
    print(J['levels at or below zero']); print({k: v for k, v in J['nonpositive'].items()}); print(J['flat_tails']); print(W.round(3).to_string(index=False)); print(J['pretrained'])


if __name__ == '__main__':
    main()
