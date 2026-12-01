"""
Prospective test of the 2026 season and of the 2027 support-price valuation (addendum to the registered analysis plan,
Hashaam 2026). Not part of the main analysis: 'register' records what was known and what was forecast when the test was
registered; 'evaluate' scores those records once later prices are in the panel.

    python prospective_2026.py register   writes results/prospective_2026_registration.json (never overwrites it)
    python prospective_2026.py evaluate   writes results/prospective_2026_evaluation.json (items without data are 'pending')

Registered, from the data used in the paper (WFP prices retrieved November 20, 2026: to August 2026 for Lahore and Multan,
to September 2026 for Karachi, Peshawar and Quetta):
 (1) the data snapshot: last month and price of each primary market, and SHA-256 checksums of the input files;
 (2) the status of every 2026-season sell-or-hold decision at the last observed month (rule B, gamma 2, base costs):
     sold in a given month, or still open. Forecasts are rebuilt with all horizons exactly as in score_benchmark.py
     (ensemble of the trained models, adaptive recalibration from January 2010); rows whose target is already observed
     reproduce results/decision_quantiles.csv.gz (checked below);
 (3) the forecasts of the January 2027 and May 2027 prices made at the last observed month of each market (19 quantiles,
     as log ratios to the origin price), for M5, SARIMA, ECM, the recalibrated ensemble, M5+R, SARIMA+R and ECM+R;
 (4) the valuation of the 2027 support price (Rs4,500 per 40 kg) from the August 2026 forecast of the May 2027 price
     (Sections 8.1-8.2 of the paper): M5 without its floor, recalibrated, with SARIMA+R and ECM+R as checks; Lahore, Multan;
 (5) the gap between the domestic price and the world price in rupees (log points, as used by M5) at the last observed
     month, with its 2006-2025 mean: where the gap is above its mean, M5 pulls the forecast down.
Evaluated:
 (a) the 2026 season, once the May 2026 - January 2027 prices and the forecasts for origins up to December 2026 are in the
     results (decisions_v3.py): H1 (recalibrated ensemble, probabilistic minus point, gamma 2, rule B; certainty equivalent
     over markets and mean realized value), H6 (M5 minus SARIMA, probabilistic), and the same tests over 2013-2026 with the
     exact one-sided sign-flip test, reported as updates of the paper's results;
 (b) the world-price term: quantile score and absolute error of the median of the registered forecasts, M5 against SARIMA,
     for the January 2027 and May 2027 prices;
 (c) the 2027 valuation: PIT of the May 2027 price under the registered forecast, whether that price fell below Rs4,500,
     and the realized payment max(4,500 - P, 0) against the expected payment;
 (d) the 2027 guarantee set in November 2026 at 85 percent of the forecast's expected May price (support_price_design.py):
     premium and payout.
"""
import gzip
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

import benchmark_local as BL
import decisions_v3 as DV
import floor_forecasts
import score_benchmark as SB
from paths import DERIVED, RAW, RESULTS

REG = RESULTS + 'prospective_2026_registration.json'
EVA = RESULTS + 'prospective_2026_evaluation.json'
G = 2
SPREAD, LAM = DV.COSTS['base']
SEASON = 2026
MAY = pd.Period(f'{SEASON}-05', 'M')
STATUS_MODELS = ['ens+R', 'ens', 'm5', 'm5+R', 'sarima', 'sarima+R', 'ecm', 'ecm+R', 'm0']
FC_MODELS = ['m5', 'sarima', 'ecm', 'ens+R', 'm5+R', 'sarima+R', 'ecm+R']
TARGETS = [pd.Period('2027-01', 'M'), pd.Period('2027-05', 'M')]
L2027 = 4500.0
VAL_ORIGIN, VAL_H = pd.Period('2026-08', 'M'), 9
PUNJAB = floor_forecasts.PUNJAB
INPUTS = [RAW + 'wfp_food_prices_pak.csv', RAW + 'CMO-Historical-Data-Monthly.xlsx', DERIVED + 'colab_panel.csv',
          DERIVED + 'panel_flags.csv', DERIVED + 'monthly_panel.csv', RESULTS + 'local_forecasts.csv.gz', RESULTS + 'colab_forecasts.csv.gz']
CODE = ['benchmark_local.py', 'score_benchmark.py', 'decisions_v3.py', 'floor_forecasts.py', 'support_price_design.py', 'prospective_2026.py',
        '../colab/wheat_benchmark_colab.ipynb']


def sha256(path):
    """SHA-256 of a file; for .gz files, of the uncompressed content (gzip headers carry a time stamp)."""
    h = hashlib.sha256()
    with (gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb')) as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def qs(y, q):
    """Quantile score of one forecast, as in score_benchmark.score: twice the mean pinball loss over the 19 levels."""
    d = y - np.asarray(q, float)
    return float(2 * np.maximum(SB.QL * d, (SB.QL - 1) * d).mean())


def panel():
    p = pd.read_csv(DERIVED + 'colab_panel.csv'); p['ym'] = pd.PeriodIndex(pd.to_datetime(p.ds), freq='M')
    fl = pd.read_csv(DERIVED + 'panel_flags.csv'); fl['ym'] = pd.PeriodIndex(pd.to_datetime(fl.ds), freq='M')
    price = {(u, m): y for u, m, y in zip(p.unique_id, p.ym, p.y)}
    imputed = {(u, m) for u, m, f in zip(fl.unique_id, fl.ym, fl.imputed) if f}
    return price, imputed


def full_forecasts():
    """All horizons for origins from May 2026, built as in score_benchmark.py (targets not yet observed are kept)."""
    F = SB.load()
    F = SB.add_ensemble(F)
    F = F[F.o >= pd.Period('2010-01', 'M')]
    F = SB.recalibrate(F)
    F = F[F.unique_id.isin(SB.PRIMARY) & (F.o >= MAY)].copy()
    DQ = pd.read_csv(RESULTS + 'decision_quantiles.csv.gz')
    DQ = DQ[DQ.unique_id.isin(SB.PRIMARY) & (DQ.o >= str(MAY))]
    K = F.assign(o=F.o.astype(str)).merge(DQ, on=['model', 'unique_id', 'o', 'h'], suffixes=('', '_dq'))
    err = float(np.abs(K[SB.QC].to_numpy() - K[[c + '_dq' for c in SB.QC]].to_numpy()).max())
    assert len(K) > 0 and err < 1e-5, err                  # decision_quantiles.csv.gz is rounded to 5 decimals
    return F, len(K), err


def register():
    if os.path.exists(REG):
        sys.exit(f'{REG} exists: the registration record is never overwritten')
    price, imputed = panel()
    _, _, pol = DV.load()
    r = pol.get(MAY) + SPREAD
    F, n_chk, err = full_forecasts()
    K = {'note': 'Registration record for the prospective test of the 2026 season and the 2027 support-price valuation; see the docstring of code/prospective_2026.py.',
         'data_retrieved': 'WFP prices retrieved November 20, 2026',
         'inputs_sha256': {os.path.relpath(p_, RESULTS + '..'): sha256(p_) for p_ in INPUTS},
         'code_sha256': {os.path.normpath(os.path.join('code', c)): sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), c)) for c in CODE},
         'check_against_decision_quantiles': {'rows': n_chk, 'max_abs_diff': err},
         'cost_of_capital_2026': r_(r), 'last': {}, 'status': [], 'forecasts': [], 'valuation_2027': {}, 'world_gap': {}}
    for uid in SB.PRIMARY:
        L = 0
        while L < 8 and price.get((uid, MAY + L + 1)) is not None and (uid, MAY + L + 1) not in imputed:
            L += 1
        last = MAY + L
        K['last'][uid] = {'month': str(last), 'price': r_(price[(uid, last)], 2)}
        R = np.array([price[(uid, MAY + k)] for k in range(L + 1)]) / price[(uid, MAY)]
        # (2) status of the 2026 decisions at the last observed month
        for m in STATUS_MODELS:
            g = F[(F.model == m) & (F.unique_id == uid)]
            for form in ('point', 'prob'):
                status, ks = 'open', None
                for km in range(L + 1):
                    q = g[g.o == MAY + km].sort_values('h')[SB.QC].to_numpy()[: 8 - km]
                    if len(q) < 8 - km:
                        status = 'no forecast'; break
                    dist = np.exp(q[:, 9:10]) if form == 'point' else np.exp(DV.to100(q))
                    now = DV.u(np.array([DV.value(R[km], km, r, LAM)]), G).mean()
                    fut = max(DV.u(DV.value(R[km] * dist[h - 1], km + h, r, LAM), G).mean() for h in range(1, 8 - km + 1))
                    if now >= fut:
                        status, ks = 'sold', km; break
                K['status'].append({'market': uid, 'model': m, 'form': form, 'status': status,
                                    'sale_month': str(MAY + ks) if ks is not None else None,
                                    'V': r_(DV.value(R[ks], ks, r, LAM)) if ks is not None else None})
        # (3) forecasts of January 2027 and May 2027 from the last observed origin
        for m in FC_MODELS:
            g = F[(F.model == m) & (F.unique_id == uid) & (F.o == last)]
            for t in TARGETS:
                row = g[g.h == (t - last).n]
                q = row[SB.QC].to_numpy()[0]
                K['forecasts'].append({'market': uid, 'model': m, 'origin': str(last), 'target': str(t), 'h': int((t - last).n),
                                       'origin_price': r_(price[(uid, last)], 2), 'q_logratio': [r_(v, 8) for v in q],
                                       'q10_rs': r_(price[(uid, last)] * np.exp(q[1]), 1), 'median_rs': r_(price[(uid, last)] * np.exp(q[9]), 1),
                                       'q90_rs': r_(price[(uid, last)] * np.exp(q[17]), 1)})
        # (5) gap to the world price, as in M5: log price minus last month's log world price (US HRW, rupees per 40 kg)
        s = BL.LOGP[uid]
        gap = (s - BL.LW1.reindex(s.index)).dropna()
        hist = gap[(gap.index >= pd.Period('2006-01', 'M')) & (gap.index <= pd.Period('2025-12', 'M'))]
        K['world_gap'][uid] = {'month': str(gap.index[-1]), 'gap': r_(gap.iloc[-1]), 'mean_2006_2025': r_(hist.mean()),
                               'above_mean': bool(gap.iloc[-1] > hist.mean())}
    # (4) the 2027 support price, valued from the August 2026 forecast of the May 2027 price
    FF = floor_forecasts.build()
    for m in [floor_forecasts.MAIN, 'sarima+R', 'ecm+R']:
        for uid in PUNJAB:
            q = FF['FK'][(m, uid, VAL_ORIGIN, VAL_H)]
            pz = FF['price'][(uid, VAL_ORIGIN)]
            P = pz * np.exp(DV.to100(q)[0])
            EP = P.mean()
            K['valuation_2027'][f'{m}|{uid}'] = {
                'origin': str(VAL_ORIGIN), 'h': VAL_H, 'origin_price': r_(pz, 2), 'q_logratio': [r_(v, 8) for v in q],
                'expected_price': r_(EP, 2), 'median_rs': r_(pz * np.exp(q[9]), 1), 'q10_rs': r_(pz * np.exp(q[1]), 1), 'q90_rs': r_(pz * np.exp(q[17]), 1),
                'p_below_pct': r_(100 * (P < L2027).mean(), 2), 'expected_payment_rs': r_(np.maximum(L2027 - P, 0).mean(), 2),
                'expected_payment_pct': r_(100 * np.maximum(L2027 - P, 0).mean() / EP, 4)}
    json.dump(K, open(REG, 'w'), indent=1)
    return K


def evaluate():
    K = json.load(open(REG))
    price, imputed = panel()
    obs = lambda uid, m: None if (uid, m) in imputed else price.get((uid, m))
    E = {'registration_file_sha256': sha256(REG)}
    # (a) the 2026 season
    X = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz')
    X = X[(X.tier == 'primary') & (X.gamma == G) & (X.costs == 'base') & (X.rule == 'B') & (X.kbar == 8)]
    ce = lambda v: DV.u_inv(DV.u(np.asarray(v, float), G).mean(), G) - 1
    blk = lambda m, f, meas: X[(X.model == m) & (X.form == f)].groupby('season').V.apply(ce if meas == 'ce' else (lambda v: v.mean() - 1))
    if (X.season == SEASON).any():
        tests = {'H1 (CE over markets)': (('ens+R', 'prob'), ('ens+R', 'point'), 'ce'),
                 'H1 (mean realized value)': (('ens+R', 'prob'), ('ens+R', 'point'), 'mean'),
                 'H6 (M5 - SARIMA, probabilistic)': (('m5', 'prob'), ('sarima', 'prob'), 'ce')}
        E['season_2026'] = {'markets': int(X[(X.season == SEASON) & (X.model == 'ens+R') & (X.form == 'prob')].unique_id.nunique())}
        for lab, (a, b, meas) in tests.items():
            d = 100 * (blk(*a, meas) - blk(*b, meas)).dropna()
            d = d[(d.index >= 2013) & (d.index <= SEASON)]
            E['season_2026'][lab] = {'2026': r_(d.get(SEASON)), 'mean_2013_2025': r_(d[d.index <= 2025].mean()),
                                     'update_2013_2026': {'seasons': int(len(d)), 'mean': r_(d.mean()), 'p_one_sided': r_(DV.signflip_p(d.to_numpy()))}}
    else:
        E['season_2026'] = 'pending: no complete 2026 season in decisions_v3_rows.csv.gz'
    # (b) the registered forecasts of January 2027 and May 2027
    rows = []
    for f in K['forecasts']:
        uid, o, t = f['market'], pd.Period(f['origin'], 'M'), pd.Period(f['target'], 'M')
        pt = obs(uid, t)
        if pt is None:
            continue
        y = float(np.log(pt / f['origin_price']))
        rows.append({'market': uid, 'model': f['model'], 'target': f['target'], 'realized': pt, 'qs': qs(y, f['q_logratio']),
                     'abs_err_median': abs(y - f['q_logratio'][9]), 'pit': float(np.interp(y, f['q_logratio'], SB.QL, left=0.025, right=0.975))})
    if rows:
        D = pd.DataFrame(rows)
        E['forecasts'] = D.round(6).to_dict('records')
        E['world_price_term'] = {}
        for t, d in D.groupby('target'):
            w = d.pivot_table(index='market', columns='model', values=['qs', 'abs_err_median'])
            if ('qs', 'm5') in w and ('qs', 'sarima') in w:
                dq = (w[('qs', 'sarima')] - w[('qs', 'm5')]).dropna()
                da = (w[('abs_err_median', 'sarima')] - w[('abs_err_median', 'm5')]).dropna()
                E['world_price_term'][t] = {'markets': int(len(dq)), 'qs_sarima_minus_m5_mean': r_(dq.mean()), 'm5_better_qs': int((dq > 0).sum()),
                                            'abs_err_sarima_minus_m5_mean': r_(da.mean()), 'm5_better_abs_err': int((da > 0).sum())}
    else:
        E['forecasts'] = 'pending: no registered target month observed yet'
    # (c) the 2027 valuation
    V = {}
    for key, v in K['valuation_2027'].items():
        uid = key.split('|')[1]
        pm = obs(uid, pd.Period('2027-05', 'M'))
        if pm is None:
            V[key] = 'pending: May 2027 price not observed'; continue
        y = float(np.log(pm / v['origin_price']))
        V[key] = {'may_2027_price': pm, 'below_4500': bool(pm < L2027), 'forecast_p_below_pct': v['p_below_pct'],
                  'pit': r_(float(np.interp(y, v['q_logratio'], SB.QL, left=0.025, right=0.975))), 'qs': r_(qs(y, v['q_logratio'])),
                  'realized_payment_rs': r_(max(L2027 - pm, 0.0), 2), 'expected_payment_rs': v['expected_payment_rs'],
                  'realized_payment_pct_of_expected_price': r_(100 * max(L2027 - pm, 0.0) / v['expected_price'], 4)}
    E['valuation_2027'] = V
    # (d) the 2027 guarantee set in November 2026
    GR = pd.read_csv(RESULTS + 'support_price_design_rows.csv')
    g = GR[(GR.model == floor_forecasts.MAIN) & (GR.lead == 'nov') & (GR.season == 2027) & np.isclose(GR.c, 0.85)]
    E['guarantee_2027'] = (g[['city', 'EP', 'G', 'prem', 'payout', 'may_price']].round(4).to_dict('records') if len(g)
                           else 'pending: no November 2026 forecast yet')
    json.dump(E, open(EVA, 'w'), indent=1, default=float)
    return E


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'evaluate'
    if mode == 'register':
        K = register()
        S = pd.DataFrame(K['status'])
        S['cell'] = [m_ if st == 'sold' else st for m_, st in zip(S.sale_month, S.status)]
        pd.set_option('display.width', 220)
        print(K['last'])
        print(S.pivot_table(index=['model', 'form'], columns='market', values='cell', aggfunc='first').to_string())
        print(pd.DataFrame(K['forecasts'])[['market', 'model', 'target', 'q10_rs', 'median_rs', 'q90_rs']].to_string(index=False))
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'q_logratio'} for k, v in K['valuation_2027'].items()}, indent=1))
        print(json.dumps(K['world_gap'], indent=1))
    else:
        print(json.dumps(evaluate(), indent=1, default=float)[:4000])
