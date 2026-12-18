"""
Prospective tests of the trade-aware M5 and of the 2027 season (second addendum to the registered analysis plan, Hashaam
2026a; the first addendum is Hashaam 2026b, code/prospective_2026.py). Not part of the main analysis.

    python prospective_2027.py register   writes results/prospective_2027_registration.json (never overwrites it)
    python prospective_2027.py evaluate   writes results/prospective_2027_evaluation.json (items without data are 'pending')

Registered, from the data used in the paper and in the first addendum (WFP prices retrieved November 20, 2026: to August
2026 for Lahore and Multan, to September 2026 for Karachi, Peshawar and Quetta), with no new data:
 (A) the trade-aware M5's forecasts of the January 2027 and May 2027 prices, made at the same origins as the first
     addendum's forecasts (the last observed month of each market), raw and recalibrated (code/m5_trade.py; 19 quantiles
     as log ratios to the origin price), with the trade channel, the gap and the slopes at those origins. Check: M5, M5+R,
     SARIMA and SARIMA+R rebuilt here reproduce the first addendum's registered forecasts.
 (B) the plan of the 2027-season test (sales May 2027 - January 2028): hypotheses, forecasters, settings, the coding of the
     2027 support price in M5 (code/floor_2027.py; the record gives the floor for a 2027-season target at each origin,
     with the frozen code and with the 2027 coding) and of trade events, and the data update.
Evaluated:
 (a) the registered forecasts once the January and May 2027 prices are in the panel (the first addendum's data update):
     quantile score and absolute error of the median, trade-aware M5 against M5 and against SARIMA, raw and recalibrated;
 (b) the 2027 season once its decisions are in results/decisions_v3_rows.csv.gz and results/m5_trade_decisions.csv:
     H1 (recalibrated ensemble, probabilistic minus point), H6 (M5 minus SARIMA) and H7 (trade-aware M5 minus M5), all
     probabilistic advice, gamma 2, rule B, base costs; single-season values and updates over 2013-2027 with the exact
     one-sided sign-flip test.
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
import floor_2027 as F27
import score_benchmark as SB
from paths import COMPILED, DERIVED, RAW, RESULTS

REG = RESULTS + 'prospective_2027_registration.json'
EVA = RESULTS + 'prospective_2027_evaluation.json'
REG26 = RESULTS + 'prospective_2026_registration.json'
G = 2
TARGETS = [pd.Period('2027-01', 'M'), pd.Period('2027-05', 'M')]
NEW = ['m5_trade', 'm5_trade+R']
CHECK = ['m5', 'm5+R', 'sarima', 'sarima+R']
INPUTS = [RAW + 'wfp_food_prices_pak.csv', RAW + 'CMO-Historical-Data-Monthly.xlsx', DERIVED + 'colab_panel.csv',
          DERIVED + 'panel_flags.csv', DERIVED + 'monthly_panel.csv', RESULTS + 'local_forecasts.csv.gz',
          COMPILED + 'trade_policy_timeline.csv', RESULTS + 'trade_state_monthly.csv', RESULTS + 'm5_trade_forecasts.csv.gz',
          RESULTS + 'm5_trade_gate.csv', RESULTS + 'm5_trade_slopes.csv', COMPILED + 'support_price_events_2027.csv', REG26]
CODE = ['benchmark_local.py', 'score_benchmark.py', 'decisions_v3.py', 'trade_state.py', 'm5_trade.py', 'floor_2027.py',
        'prospective_2027.py']
TEST_2027 = {
    'season': 2027, 'sales': 'May 2027 to January 2028 (rule B decides in May-December; an open decision sells in January 2028)',
    'markets': SB.PRIMARY, 'gamma': G, 'rule': 'B', 'costs': {'credit_spread': DV.COSTS['base'][0], 'loss_per_month': DV.COSTS['base'][1],
                                                              'storage_per_month': DV.C_STORE},
    'forecasters': 'the 24 of the paper (12 approaches, raw and recalibrated) plus the trade-aware M5, raw and recalibrated',
    'hypotheses': {
        'H1': 'recalibrated ensemble, probabilistic minus point advice, certainty-equivalent gain (CE over markets; also the mean realized value)',
        'H6': 'M5 minus SARIMA, probabilistic advice, CE gain',
        'H7': 'trade-aware M5 minus M5, probabilistic advice, CE gain'},
    'statistics': 'the 2027 value of each difference (no p-value for one season) and, as updates, the mean over 2013-2027 '
                  'with the exact one-sided sign-flip test',
    'models': 'refit in April 2027, as every April in the paper; no parameter changes; the Colab notebook is rerun for the new origins, as in the first addendum',
    'floor_2027': 'code/floor_2027.py with data/compiled/support_price_events_2027.csv, wired into benchmark_local.floor_for '
                  'for targets in the 2027 season only, after the first addendum has been evaluated with the frozen code',
    'trade_events': 'new rows in data/compiled/trade_policy_timeline.csv for decisions made public after the last row, with '
                    'source and public date, checked by two co-authors who read the sources for the policy only, coded in '
                    'trade_state.py with the existing rules, committed before the 2027-season prices are downloaded',
    'data_update': 'once, after the January 2028 price is published for all five markets or on June 30, 2028, whichever '
                   'comes first; the paper\'s processing rules apply'}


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


def forecasts():
    """Trade-aware M5, M5 and SARIMA as log ratios, recalibrated as in m5_trade.py and score_benchmark.py."""
    price, imputed = panel()
    LF = pd.read_csv(RESULTS + 'local_forecasts.csv.gz')
    LF = LF[LF.model.isin(['sarima', 'm5'])]
    V = pd.read_csv(RESULTS + 'm5_trade_forecasts.csv.gz')
    F = pd.concat([V, LF[V.columns]], ignore_index=True)
    F = F[F.unique_id.isin(SB.PRIMARY)].copy()
    F['o'] = pd.PeriodIndex(F.origin, freq='M')
    p0 = np.array([price.get((a, o), np.nan) for a, o in zip(F.unique_id, F.o)])
    tgt = [o + int(h) for o, h in zip(F.o, F.h)]
    p1 = np.array([price.get((a, t), np.nan) for a, t in zip(F.unique_id, tgt)])
    F['masked'] = [((a, o) in imputed) or ((a, t) in imputed) for a, o, t in zip(F.unique_id, F.o, tgt)]
    F[SB.QC] = np.sort(np.log(F[SB.QC].to_numpy(float) / p0[:, None]), axis=1); F['y'] = np.log(p1 / p0)
    F = F[['model', 'unique_id', 'o', 'h'] + SB.QC + ['y', 'masked']]
    F = F[F.o >= pd.Period('2010-01', 'M')]
    return SB.recalibrate(F), price


def register():
    if os.path.exists(REG):
        sys.exit(f'{REG} exists: the registration record is never overwritten')
    K26 = json.load(open(REG26))
    F, price = forecasts()
    K = {'note': 'Registration record for the prospective tests of the trade-aware M5 and of the 2027 season (second addendum); '
                 'see the docstring of code/prospective_2027.py.',
         'data_retrieved': 'WFP prices retrieved November 20, 2026 (no new data since the first addendum)',
         'inputs_sha256': {os.path.relpath(p_, RESULTS + '..'): sha256(p_) for p_ in INPUTS},
         'code_sha256': {os.path.normpath(os.path.join('code', c)): sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), c)) for c in CODE},
         'first_addendum_record_sha256': sha256(REG26),
         'last': K26['last'], 'forecasts': [], 'check_against_first_addendum': {}, 'origin_state': {}, 'test_2027': TEST_2027}
    gate = pd.read_csv(RESULTS + 'm5_trade_gate.csv')
    slopes = pd.read_csv(RESULTS + 'm5_trade_slopes.csv')
    worst = {m: 0.0 for m in CHECK}
    for uid in SB.PRIMARY:
        o = pd.Period(K26['last'][uid]['month'], 'M')
        p0 = price[(uid, o)]
        assert abs(p0 - K26['last'][uid]['price']) < 1e-9
        for t in TARGETS:
            h = (t - o).n
            for m in NEW + CHECK:
                row = F[(F.model == m) & (F.unique_id == uid) & (F.o == o) & (F.h == h)]
                assert len(row) == 1, (m, uid, o, h)
                q = row[SB.QC].to_numpy(float)[0]
                if m in CHECK:                        # the first addendum's forecasts, rebuilt here
                    ref = next(r for r in K26['forecasts'] if r['market'] == uid and r['model'] == m and r['target'] == str(t))
                    worst[m] = max(worst[m], float(np.abs(q - np.asarray(ref['q_logratio'])).max()))
                    continue
                K['forecasts'].append({'market': uid, 'model': m, 'origin': str(o), 'target': str(t), 'h': h, 'origin_price': r_(p0, 2),
                                       'q_logratio': [r_(x, 8) for x in q], 'q10_rs': r_(p0 * np.exp(q[1]), 1),
                                       'median_rs': r_(p0 * np.exp(q[9]), 1), 'q90_rs': r_(p0 * np.exp(q[17]), 1)})
        g = gate[(gate.unique_id == uid) & (gate.origin == str(o))].iloc[0]
        cut = f'{BL.season_of(o)}-04'
        s = slopes[(slopes.unique_id == uid) & (slopes.cut == cut)].iloc[0]
        K['origin_state'][uid] = {'origin': str(o), 'gap_minus_mean': r_(g.d), 'channel': g.channel, 'channel_open': bool(g.open),
                                  'refit': cut, 'slope_trade_aware': r_(s.beta), 'slope_m5': r_(s.beta_m5),
                                  'months_open_in_fit': int(s.n_open), 'rows_in_fit': int(s.n_rows)}
    K['check_against_first_addendum'] = {m: r_(v, 8) for m, v in worst.items()}
    assert max(worst.values()) < 2e-5, worst
    # the 2027 floor: what the frozen code and the 2027 coding give for a 2027-season target (May 2027) at each origin
    E = F27.events()
    fr = lambda fq: dict(zip(['F', 'q'], [None if np.isnan(fq[0]) else fq[0], fq[1]]))
    may27 = pd.Period('2027-05', 'M')
    K['floor_2027'] = {'events_sha256': sha256(F27.EVENTS),
                       'frozen_code': {str(o): fr(BL.floor_for(o, may27)) for o in pd.period_range('2026-08', '2026-12', freq='M')},
                       'with_2027_coding': {str(o): fr(F27.floor_2027(o, may27, E)) for o in pd.period_range('2026-08', '2027-12', freq='M')}}
    json.dump(K, open(REG, 'w'), indent=1, default=float)
    return K


def evaluate():
    K = json.load(open(REG))
    K26 = json.load(open(REG26))
    price, imputed = panel()
    obs = lambda uid, m: None if (uid, m) in imputed else price.get((uid, m))
    E = {'registration_file_sha256': sha256(REG)}
    # (a) the registered forecasts of January and May 2027: trade-aware M5 against the first addendum's M5 and SARIMA
    rows = []
    for f in K['forecasts'] + [r for r in K26['forecasts'] if r['model'] in CHECK]:
        uid, t = f['market'], pd.Period(f['target'], 'M')
        pt = obs(uid, t)
        if pt is None:
            continue
        y = float(np.log(pt / f['origin_price']))
        rows.append({'market': uid, 'model': f['model'], 'target': f['target'], 'realized': pt, 'qs': qs(y, f['q_logratio']),
                     'abs_err_median': abs(y - f['q_logratio'][9])})
    if rows:
        D = pd.DataFrame(rows)
        E['forecasts'] = D.round(6).to_dict('records')
        E['trade_aware'] = {}
        for t, d in D.groupby('target'):
            w = d.pivot_table(index='market', columns='model', values=['qs', 'abs_err_median'])
            for a, b in [('m5_trade', 'm5'), ('m5_trade+R', 'm5+R'), ('m5_trade', 'sarima'), ('m5_trade+R', 'sarima+R')]:
                if ('qs', a) in w and ('qs', b) in w:
                    dq = (w[('qs', b)] - w[('qs', a)]).dropna(); da = (w[('abs_err_median', b)] - w[('abs_err_median', a)]).dropna()
                    E['trade_aware'][f'{t}|{a} vs {b}'] = {'markets': int(len(dq)), 'qs_other_minus_trade_aware_mean': r_(dq.mean()),
                                                         'trade_aware_better_qs': int((dq > 0).sum()), 'abs_err_other_minus_trade_aware_mean': r_(da.mean()),
                                                         'trade_aware_better_abs_err': int((da > 0).sum())}
    else:
        E['forecasts'] = 'pending: no registered target month observed yet'
    # (b) the 2027 season
    X = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz')
    X = X[(X.tier == 'primary') & (X.gamma == G) & (X.costs == 'base') & (X.rule == 'B') & (X.kbar == 8)]
    T = pd.read_csv(RESULTS + 'm5_trade_decisions.csv')
    T = T[(T.tier == 'primary') & (T.gamma == G)] if 'tier' in T else T
    ce = lambda v: DV.u_inv(DV.u(np.asarray(v, float), G).mean(), G) - 1
    def blk(src, m, f, meas):
        return src[(src.model == m) & (src.form == f)].groupby('season').V.apply(ce if meas == 'ce' else (lambda v: v.mean() - 1))
    if (X.season == 2027).any() and (T.season == 2027).any():
        tests = {'H1 (CE over markets)': (X, ('ens+R', 'prob'), X, ('ens+R', 'point'), 'ce'),
                 'H1 (mean realized value)': (X, ('ens+R', 'prob'), X, ('ens+R', 'point'), 'mean'),
                 'H6 (M5 - SARIMA, probabilistic)': (X, ('m5', 'prob'), X, ('sarima', 'prob'), 'ce'),
                 'H7 (trade-aware M5 - M5, probabilistic)': (T, ('m5_trade', 'prob'), T, ('m5', 'prob'), 'ce')}
        E['season_2027'] = {}
        for lab, (sa, a, sb, b, meas) in tests.items():
            d = 100 * (blk(sa, *a, meas) - blk(sb, *b, meas)).dropna()
            d = d[(d.index >= 2013) & (d.index <= 2027)]
            E['season_2027'][lab] = {'2027': r_(d.get(2027)), 'update_2013_2027': {'seasons': int(len(d)), 'mean': r_(d.mean()),
                                                                                    'p_one_sided': r_(DV.signflip_p(d.to_numpy()))}}
    else:
        E['season_2027'] = 'pending: no complete 2027 season in the decision files'
    json.dump(E, open(EVA, 'w'), indent=1, default=float)
    return E


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'evaluate'
    if mode == 'register':
        K = register()
        pd.set_option('display.width', 220)
        print(pd.DataFrame(K['forecasts'])[['market', 'model', 'target', 'q10_rs', 'median_rs', 'q90_rs']].to_string(index=False))
        print(json.dumps(K['origin_state'], indent=1))
        print('check against the first addendum:', K['check_against_first_addendum'])
        print('floor 2027:', json.dumps(K['floor_2027'], indent=1))
    else:
        print(json.dumps(evaluate(), indent=1, default=float)[:4000])
