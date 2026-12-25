"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 5, before it was run): how good is the approximation of
Equation 7, where did waiting end, and how close were the switches to the threshold?

1 Equation 7  ln M - ln C ~ median(Z) - mean(Z) + (gamma - 1) var(Z) / 2, Z the log of the net payoff of one waiting time. Error by
              waiting time, share of wrong sell-or-wait actions when C is replaced by the approximation, storage fees of 0, 0.3, 0.6 and
              1 percent, for the paper's 24 forecasters at gamma 2; also the version for the log price that ignores the fee.
2 Follow-up   every market-season in which the median and the recalibrated distribution (or the recent errors) sell in different
              months: the month the waiting adviser aimed for when they split, the month it finally sold, and the gain.
3 Processor   the same decisions with SARIMA, ETS, MS-AR and M5 refitted under another OpenBLAS setting (kernel_check.py), with the
              distance to the action threshold.
4 Near ties   sell when the estimated gain from waiting is below 0.25, 0.5, 1 or 2 percent of the sale value.
5 Screen      flag a decision when the median gain from waiting is small relative to the 80 percent range of recent errors; the
              cut-off flags 95 percent of the switches of earlier seasons (24 forecasters pooled).
6 Rule A      one sale month chosen in May, next to rule B, for all six ways.
Outputs: results/theory_checks.json, results/eq7_errors.csv, results/switch_followup.csv, results/switch_margins.csv
"""
import json
import os

import numpy as np
import pandas as pd

import decisions_v3 as DV
import deep_refits as DR
import paired_tests as PT
import point_risk as PR
import rebuild_ways as RW
import score_benchmark as SB
from paths import RESULTS

G = 2
KEY = ['unique_id', 'season']
BASE = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
SPREAD, LAM = DV.COSTS['base']
C0 = DV.C_STORE


def season_diff(X, a, b, stat='mean', col='V'):
    f = (lambda v: 100 * v.mean()) if stat == 'mean' else (lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), G).mean(), G))
    x = X[X.way == a].groupby('season')[col].apply(f) - X[X.way == b].groupby('season')[col].apply(f)
    return x.where(x.abs() > 1e-6, 0.0)


def short(X, a, b, stat='mean', col='V'):
    x = season_diff(X, a, b, stat, col); d = PT.describe(x.to_numpy(), list(x.index), 1.0)
    return {k: d[k] for k in ('mean', 'ci90', 'p_greater', 'positive', 'negative', 'zero')}


def decide_tol(R, dist, r, form, tol):
    """Rule B, but wait only if the certainty equivalent of waiting exceeds the value of selling now by more than tol (a share)."""
    for km in range(8):
        now = DV.value(R[km], km, r, LAM)
        fut = max(DV.u_inv(DV.u(DV.value(R[km] * dist[form][km][h - 1], km + h, r, LAM), G).mean(), G) for h in range(1, 9 - km))
        if now * (1 + tol) >= fut:
            return DV.value(R[km], km, r, LAM), km
    return DV.value(R[8], 8, r, LAM), 8


def main():
    J = {}
    D, price, pol = DV.load(); D = D[D.unique_id.isin(DV.PRIMARY)]
    rate = lambda s: pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD
    E = PR.past_errors()
    allc = {k: v for k, v in DV.build_cases(D[D.model.isin(BASE + [b + '+R' for b in BASE])], price).items() if 2013 <= k[2] <= 2025}

    # ---- 1. Equation 7 by waiting time, all origins
    rows, act = [], []
    for fee in (0.0, 0.003, 0.006, 0.010):
        DV.C_STORE = fee
        for (m, u, s), (R, F) in allc.items():
            r = rate(s)
            for km, q in F.items():
                Y = DV.to100(q); d = np.exp(Y); now = DV.value(R[km], km, r, LAM); ex, ap = [], []
                for h in range(1, 9 - km):
                    X = np.maximum(DV.value(R[km] * d[h - 1], km + h, r, LAM), 1e-6); M = max(DV.value(R[km] * np.exp(q[h - 1, 9]), km + h, r, LAM), 1e-6); Z = np.log(X); z_med = np.log(M)
                    c = np.log(DV.u_inv(DV.u(X, G).mean(), G)); a7 = z_med - Z.mean() + (G - 1) * Z.var() / 2; ay = q[h - 1, 9] - Y[h - 1].mean() + (G - 1) * Y[h - 1].var() / 2
                    rows.append((fee, m, h, 100 * (z_med - c), 100 * abs(a7 - (z_med - c)), 100 * abs(ay - (z_med - c))))
                    ex.append((z_med, c)); ap.append((z_med - a7, z_med - ay))
                ex, ap, ln = np.array(ex), np.array(ap), np.log(max(now, 1e-6))
                act.append((fee, m, km, ln >= ex[:, 1].max(), ln >= ap[:, 0].max(), ln >= ap[:, 1].max(), ln >= ex[:, 0].max(), int(ex[:, 0].argmax() != ex[:, 1].argmax())))
    DV.C_STORE = C0
    T = pd.DataFrame(rows, columns=['fee', 'model', 'wait', 'exact', 'err_z', 'err_y']); A = pd.DataFrame(act, columns=['fee', 'model', 'km', 'sell_exact', 'sell_z', 'sell_y', 'sell_median', 'best_waits_differ'])
    t = T.groupby(['fee', 'wait']).agg(n=('err_z', 'size'), exact_median=('exact', 'median'), err_z_median=('err_z', 'median'), err_z_p90=('err_z', lambda v: v.quantile(0.9)), err_y_median=('err_y', 'median'), err_y_p90=('err_y', lambda v: v.quantile(0.9))).reset_index()
    t.to_csv(RESULTS + 'eq7_errors.csv', index=False, float_format='%.5f')
    J['eq7'] = {}
    for scope, sel in (('24 forecasters', slice(None)), ('ens+R', 'ens+R')):
        for fee, d in A.groupby('fee'):
            d = d if scope != 'ens+R' else d[d.model == 'ens+R']; e = T[(T.fee == fee) & ((T.model == 'ens+R') if scope == 'ens+R' else True)]
            J['eq7'][f'{scope}|fee {fee:g}'] = dict(decisions=len(d), wrong_action_pct=100 * float((d.sell_exact != d.sell_z).mean()), wrong_action_log_price_pct=100 * float((d.sell_exact != d.sell_y).mean()), disagree_with_median_pct=100 * float((d.sell_exact != d.sell_median).mean()),
                                                    best_waits_differ_pct=100 * float(d.best_waits_differ.mean()), err_median=float(e.err_z.median()), err_p90=float(e.err_z.quantile(0.9)), err_log_price_median=float(e.err_y.median()), err_log_price_p90=float(e.err_y.quantile(0.9)))

    # ---- the six ways of the ensemble
    ens = D[D.model == 'ens'].reset_index(drop=True); Q = {'raw': ens, 'recal': D[D.model == 'ens+R'].reset_index(drop=True)}
    for w, (q, *_) in PR.pr_quantiles(E[E.model == 'ens'], ens).items():
        d = ens.copy(); d[DV.QC] = q; Q[w] = d
    cs = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q.items()}

    def dists(cs, u, s):
        x = {w: {km: np.exp(DV.to100(q)) for km, q in cs[w][(w, u, s)][1].items()} for w in cs}
        x['median'] = {km: np.exp(q[:, 9:10]) for km, q in cs['raw'][('raw', u, s)][1].items()}
        if 'recal' in x:
            x['mean'] = {km: v.mean(axis=1, keepdims=True) for km, v in x['recal'].items()}
        return cs['raw'][('raw', u, s)][0], x
    cases = {(u, s): dists(cs, u, s) for (_, u, s) in cs['raw'] if 2013 <= s <= 2025}

    def options(R, x, r, w, km):
        now = DV.value(R[km], km, r, LAM); ce = np.array([DV.u_inv(DV.u(DV.value(R[km] * x[w][km][h - 1], km + h, r, LAM), G).mean(), G) for h in range(1, 9 - km)])
        return now, ce

    # ---- 2. follow-up of every split, 6. rule A
    fol, ab = [], []
    for (u, s), (R, x) in sorted(cases.items()):
        r = rate(s); k = {}
        for w in ('median', 'mean', 'pr', 'pr36', 'raw', 'recal'):
            for rule in ('A', 'B'):
                V, kk = DV.decide(R, x, G, r, LAM, w, rule, 8); ab.append((w, rule, u, s, round(V, 8), kk)); k[(w, rule)] = kk
        for w in ('recal', 'pr36'):
            a, b = k[('median', 'B')], k[(w, 'B')]
            if a == b:
                continue
            km = min(a, b); waiter = 'median' if a > b else w; now, ce = options(R, x, r, waiter, km); aim = km + int(ce.argmax()) + 1; sold = max(a, b)
            fol.append(dict(compared=w, market=u.split('_')[-1], season=s, split_month=km, waits=waiter, aimed_for=aim, sold=sold, sold_as_planned=aim == sold, expected_gain_pct=100 * float(ce.max() / now - 1), realized_gain_pp=100 * float(DV.value(R[sold], sold, r, LAM) - now),
                            gain_if_sold_as_planned_pp=100 * float(DV.value(R[aim], aim, r, LAM) - now)))
    F2 = pd.DataFrame(fol); F2.to_csv(RESULTS + 'switch_followup.csv', index=False, float_format='%.4f')
    J['followup'] = {w: dict(splits=len(d), median_waits=int((d.waits == 'median').sum()), sold_as_planned=int(d.sold_as_planned.sum()), sold_later=int((d.sold > d.aimed_for).sum()), sold_earlier=int((d.sold < d.aimed_for).sum()), waiting_paid=int((d.realized_gain_pp > 0).sum()),
                             mean_expected_gain_pct=float(d.expected_gain_pct.mean()), mean_realized_gain_pp=float(d.realized_gain_pp.mean())) for w, d in F2.groupby('compared')}
    AB = pd.DataFrame(ab, columns=['way', 'rule', 'unique_id', 'season', 'V', 'k'])
    J['rules'] = {}
    for rule in ('A', 'B'):
        X = AB[AB.rule == rule]; med = X[X.way == 'median'].set_index(KEY).k
        for w in ('mean', 'pr', 'pr36', 'raw', 'recal'):
            J['rules'][f'{rule}|{w} - median'] = {'same_month': int((X[X.way == w].set_index(KEY).k == med).sum()), **short(X, w, 'median'), 'ce': short(X, w, 'median', 'ce')['mean']}
        J['rules'][f'{rule}|pr36 - recal'] = {'same_month': int((X[X.way == 'pr36'].set_index(KEY).k == X[X.way == 'recal'].set_index(KEY).k).sum()), **short(X, 'pr36', 'recal'), 'ce': short(X, 'pr36', 'recal', 'ce')['mean']}
    T4 = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz').pivot(index=KEY, columns='way', values='V_B')                   # Table 4 of this run
    assert abs(J['rules']['B|recal - median']['mean'] - 100 * (T4['recal'] - T4['median']).groupby('season').mean().mean()) < 1e-4

    # ---- 3. another processor setting
    path = RESULTS + 'other_kernel_forecasts.csv.gz'
    if os.path.exists(path):
        full = SB.load(); N = pd.read_csv(path); N['o'] = pd.PeriodIndex(N.origin, freq='M')
        p0 = np.array([price[(u, o)] for u, o in zip(N.unique_id, N.o)]); N[DV.QC] = np.sort(np.log(N[DV.QC].to_numpy(float) / p0[:, None]), axis=1)
        old = full[full.model.isin(N.model.unique()) & full.unique_id.isin(DV.PRIMARY)]
        new = old[['model', 'unique_id', 'o', 'h', 'y', 'masked']].merge(N[['model', 'unique_id', 'o', 'h'] + DV.QC], on=['model', 'unique_id', 'o', 'h'], how='left'); assert new[DV.QC].notna().all().all()
        diff = np.abs(new[DV.QC].to_numpy() - old[DV.QC].to_numpy()).max(1)
        J['kernel'] = {'forecast_rows': len(old), 'rows_moving_more_than_0.001': int((diff > 1e-3).sum()), 'by_model': {m: dict(rows=int((old.model == m).sum()), moved=int((diff[(old.model == m).to_numpy()] > 1e-3).sum()), max_change=float(diff[(old.model == m).to_numpy()].max())) for m in N.model.unique()}}
        Gn = pd.concat([full[~full.index.isin(old.index)], new[full.columns]], ignore_index=True)
        Q2 = RW.quantiles(Gn); S2 = RW.sales(Q2, price, pol); cs2 = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q2.items()}
        S1 = RW.sales({w: Q[w] for w in ('raw', 'recal', 'pr', 'pr36')}, price, pol); RW.check(S1)
        rows = DR.evaluation_keys()

        def m5_sarima(F):                                                # H6: both with their distribution as issued, seasonal certainty equivalent (added in v1.25)
            Y = pd.concat([(lambda z: z[z.way == 'raw'].assign(way=m))(RW.sales(RW.quantiles(F, base=m), price, pol)) for m in ('m5', 'sarima')]).rename(columns={'V_B': 'V', 'k_B': 'k'})
            return Y, short(Y, 'm5', 'sarima', 'ce')
        ks = {}
        for lab, S, F in (('stored', S1, full), ('other', S2, Gn)):
            X = S.rename(columns={'V_B': 'V', 'k_B': 'k'}); kk = X.pivot(index=KEY, columns='way', values='k')
            J['kernel'][lab] = {'h1_same_month': int((kk.recal == kk['median']).sum()), 'h1': short(X, 'recal', 'median'), 'h1_ce': short(X, 'recal', 'median', 'ce'), 'pr36 - recal': short(X, 'pr36', 'recal'), 'pr36_recal_same_month': int((kk.pr36 == kk.recal).sum()),
                                'below_cost': {w: int((d.V_SF < d.b - 1e-12).sum()) for w, d in S.groupby('way')}}
            Y, J['kernel'][lab]['m5 - sarima'] = m5_sarima(F); ks[lab] = Y.set_index(['way'] + KEY).k
            sc = DR.forecast_scores(F[F.unique_id.isin(DV.PRIMARY) & F.model.isin(SB.TRAINED)].reset_index(drop=True), rows); J['kernel'][lab]['scores'] = {w: sc[w] for w in ('median', 'raw', 'recal', 'pr', 'pr36')}
        J['kernel']['changed_sale_months_by_model'] = {m: int((ks['stored'].loc[m] != ks['other'].loc[m]).sum()) for m in ('m5', 'sarima')}
        a, b = S1.set_index(['way'] + KEY), S2.set_index(['way'] + KEY)
        J['kernel']['changed_sale_months'] = {w: int((a.loc[w].k_B != b.loc[w].k_B).sum()) for w in S1.way.unique()}; J['kernel']['changed_sale_months_SF'] = {w: int((a.loc[w].k_SF != b.loc[w].k_SF).sum()) for w in S1.way.unique()}
        mar = []                                                         # the threshold gap of every split, under both settings
        for (u, s), (R, x) in sorted(cases.items()):
            R2, x2 = dists(cs2, u, s); r = rate(s)
            for w in ('recal', 'pr36'):
                k1 = (int(a.loc[('median', u, s)].k_B), int(a.loc[(w, u, s)].k_B)); k2 = (int(b.loc[('median', u, s)].k_B), int(b.loc[(w, u, s)].k_B))
                if k1[0] == k1[1] and k2[0] == k2[1]:
                    continue
                km = min(k1) if k1[0] != k1[1] else min(k2)
                g = lambda z, v: 100 * float(options(R, z, r, v, km)[1].max() / options(R, z, r, v, km)[0] - 1)
                mar.append(dict(compared=w, market=u.split('_')[-1], season=s, month=km, k_median=k1[0], k_way=k1[1], k_median_other=k2[0], k_way_other=k2[1], median_gap_pct=g(x, 'median'), way_gap_pct=g(x, w), median_gap_other_pct=g(x2, 'median'), way_gap_other_pct=g(x2, w), same_split=k1 == k2))
        Mg = pd.DataFrame(mar); Mg.to_csv(RESULTS + 'switch_margins.csv', index=False, float_format='%.4f')
        J['kernel']['splits'] = {w: dict(listed=len(d), same_in_both=int(d.same_split.sum()), largest_gap_among_changed_pct=float(np.minimum(d.median_gap_pct.abs(), d.way_gap_pct.abs())[~d.same_split].max()) if (~d.same_split).any() else None) for w, d in Mg.groupby('compared')}

    # ---- 4. near ties
    J['near_ties'] = {}
    for tol in (0.0, 0.0025, 0.005, 0.01, 0.02):
        X = pd.DataFrame([(w, u, s, *decide_tol(R, x, rate(s), w, tol)) for (u, s), (R, x) in cases.items() for w in ('median', 'recal', 'pr36')], columns=['way', 'unique_id', 'season', 'V', 'k']); X['V'] = X.V.round(8); kk = X.pivot(index=KEY, columns='way', values='k')
        if tol == 0.0:
            assert (kk.recal == AB[(AB.way == 'recal') & (AB.rule == 'B')].set_index(KEY).k.sort_index()).all()
        J['near_ties'][f'{100 * tol:g} percent'] = {'recal_median_same': int((kk.recal == kk['median']).sum()), 'recal - median': short(X, 'recal', 'median'), 'recal - median ce': short(X, 'recal', 'median', 'ce')['mean'], 'pr36_recal_same': int((kk.pr36 == kk.recal).sum()), 'pr36 - recal': short(X, 'pr36', 'recal'), 'mean_month': {w: float(kk[w].mean()) for w in kk}}

    # ---- 5. a screen that needs the median only
    pts = []
    for m in BASE:
        dm = D[D.model == m].reset_index(drop=True); q36 = dm.copy(); q36[DV.QC] = PR.pr_quantiles(E[E.model == m], dm)['pr36'][0]; c36 = DV.build_cases(q36, price)
        for f in (m, m + '+R'):
            for (u, s) in cases:
                R, F = allc[(f, u, s)]; r = rate(s)
                for km, q in F.items():
                    now = DV.value(R[km], km, r, LAM); Vm = np.array([DV.value(R[km] * np.exp(q[h - 1, 9]), km + h, r, LAM) for h in range(1, 9 - km)]); d = np.exp(DV.to100(q))
                    ce = max(DV.u(DV.value(R[km] * d[h - 1], km + h, r, LAM), G).mean() for h in range(1, 9 - km)); j = int(Vm.argmax()); w = c36[(m, u, s)][1][km][j]
                    pts.append((f, u, s, km, abs(np.log(max(Vm.max(), 1e-6) / max(now, 1e-6))) / (w[17] - w[1]), bool(now >= Vm.max()), bool(DV.u(np.array([now]), G)[0] >= ce)))
    P = pd.DataFrame(pts, columns=['model', 'unique_id', 'season', 'km', 'z', 'sell_median', 'sell_dist']); P['switch'] = P.sell_median != P.sell_dist; res = []
    for s in range(2016, 2026):
        past = P[(P.season < s) & P.switch].z; cut = float(np.quantile(past, 0.95, method='higher')) if len(past) else 0.0; now = P[P.season == s]; res.append(now.assign(flag=now.z <= cut, cut=cut))
    Rz = pd.concat(res)
    J['screen'] = {lab: dict(decisions=len(d), flagged_pct=100 * float(d.flag.mean()), switches=int(d.switch.sum()), switches_caught=int((d.switch & d.flag).sum())) for lab, d in (('24 forecasters', Rz), ('ens+R', Rz[Rz.model == 'ens+R']))}
    J['screen']['cut_by_season'] = {int(s): float(v) for s, v in Rz.groupby('season').cut.first().items()}
    json.dump(J, open(RESULTS + 'theory_checks.json', 'w'), indent=1)
    print(t[t.fee == 0.003].round(3).to_string(index=False)); print(pd.DataFrame(J['eq7']).T.round(2).to_string()); print(F2.round(2).to_string(index=False)); print(J['followup'])
    print(json.dumps(J.get('kernel'), indent=0)); print(Mg.round(2).to_string(index=False) if os.path.exists(path) else 'no other kernel')
    print(json.dumps(J['near_ties'], indent=0)); print(J['screen']); print(json.dumps(J['rules'], indent=0))


if __name__ == '__main__':
    main()
