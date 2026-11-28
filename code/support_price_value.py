"""
Exploratory (not in the analysis plan; added in v1.10): what the support price is worth, valued with the probabilistic forecasts.

A support price L at which a farmer can sell at harvest pays max(L - P, 0) on top of the market price P, so it works like a put
option written by the state. Studies of US price supports valued such floors as options with volatility read from futures and
options markets. Pakistan has no liquid wheat futures or options market, so here the probabilistic forecasts supply the price
distribution.

For each harvest s (May of year s) with a support price, we take the forecast of the May price made
  (a) in August of s-1, nine months ahead (before sowing; the latest origin available for the 2027 harvest), and
  (b) in April of s, one month ahead (when procurement starts),
from models that do not build in the floor:
  main   M5 without its floor (SARIMA plus the world-price pull; the 'm5_nofloor' variant of the ablation), recalibrated (+R)
  checks SARIMA+R and ECM+R; the raw (not recalibrated) main model
Markets: Lahore and Multan (Punjab, where most procurement happens); measures are averaged over the two. All five primary
markets as a check. The floor L is the support price in force at harvest s (data/compiled/support_prices.csv; 2027 = the
"illustrative" Rs4,500 per 40 kg set on October 23, 2026). The valuation asks what a guarantee to sell at L in May is worth
given what the forecaster knew at the origin; in most years L was announced after the August origin.

Measures, in percent of the forecast's expected May price E[P] (19 quantiles interpolated to 100 levels with linear tails,
decisions_v3.to100, as in the decision analysis):
  point      max(L - median, 0)              what the single-number (median) forecast says the floor is worth
  payment    E[max(L - P, 0)]                expected payment from the floor (value to a risk-neutral farmer who can sell to the state;
                                             expected price support per unit the state buys)
  transfer   max(L - E[P], 0)                the part that is a plain transfer (floor above the expected price)
  insurance  payment - transfer (>= 0)       the part that pays only because the price is uncertain
  ce{g}      CE_g(max(P, L)) - CE_g(P)       value to a farmer with constant relative risk aversion g = 1, 2 (main), 4
  p_below    P(P < L), percent
Realized (ex post): max(L - P_May, 0) / P_May, the gain from selling at the support price instead of the market in May.
Checks of the forecast distribution at these two origins: share of realized May prices below the forecast 10th and above the
90th percentile, and the Brier score of p_below against whether the May price was below L.

Output: results/support_price_value_rows.csv (one row per model x origin x market x harvest),
        results/support_price_value.csv (mean of Lahore and Multan), results/support_price_value.json (key numbers)
"""
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import score_benchmark as SBM
from decisions_v3 import to100, u, u_inv

from paths import RAW, COMPILED, DERIVED, RESULTS, ARCHIVE, FIGS, EXPLORATORY, COLAB  # noqa: F401
B = RESULTS
QC = SBM.QC
PUNJAB = ['wfp_wheat_Lahore', 'wfp_wheat_Multan']
SERIES = SBM.PRIMARY
MAIN = 'm5_nofloor+R'
MODELS = [MAIN, 'sarima+R', 'ecm+R', 'm5_nofloor']
GAMMAS = (1, 2, 4)
L2027 = 4500.0                                  # "illustrative" price for 2027, set on October 23, 2026 (The Nation)
LEADS = {'aug': ('August, 9 months ahead', lambda s: pd.Period(f'{s - 1}-08', 'M')),
         'apr': ('April, 1 month ahead', lambda s: pd.Period(f'{s}-04', 'M'))}

# ---------------------------------------------------------------- forecasts: M5 without its floor, rebuilt as in the ablation
LF = pd.read_csv(B + 'local_forecasts.csv.gz')
LF = LF[LF.unique_id.isin(SERIES) & LF.model.isin(['sarima', 'ecm', 'm5'])].copy()
LF['o'] = pd.PeriodIndex(LF.origin, freq='M')
rows = []
for uid, g in LF[LF.model == 'sarima'].groupby('unique_id'):
    s = BL.LOGP[uid]
    g = g.sort_values(['o', 'h'])
    for cut, gc in g.groupby(g.o.map(lambda p: pd.Period(f'{BL.season_of(p)}-04', 'M'))):
        sar = {o: np.log(go[QC].to_numpy(float)) - s[o] for o, go in gc.groupby('o') if len(go) == BL.H}
        orgs = sorted(sar)
        for name, use_floor in [('m5_nofloor', False), ('m5_full', True)]:
            res = BL.m_m5(s, cut, orgs, uid, sar, use_gap=True, use_floor=use_floor)
            for o, Q in res.items():
                lvl = np.exp(s[o] + np.sort(Q, axis=1))
                for h in range(BL.H):
                    rows.append((name, uid, str(o), h + 1, *lvl[h]))
V = pd.DataFrame(rows, columns=['model', 'unique_id', 'origin', 'h'] + QC)

# check: the rebuilt full model reproduces the stored M5 (same code path as ablation_m5_v3.py)
chk = V[V.model == 'm5_full'].merge(LF[LF.model == 'm5'][['unique_id', 'origin', 'h'] + QC], on=['unique_id', 'origin', 'h'], suffixes=('', '_st'))
rebuild_err = float(np.abs(np.log(chk[QC].to_numpy(float) / chk[[c + '_st' for c in QC]].to_numpy(float))).max())
assert rebuild_err < 1e-5, rebuild_err          # stored forecasts are rounded to about 6 significant digits

# log ratios to the origin price and recalibration, exactly as in score_benchmark.py
panel = pd.read_csv(DERIVED + 'colab_panel.csv'); panel['ym'] = pd.PeriodIndex(pd.to_datetime(panel.ds), freq='M')
flags = pd.read_csv(DERIVED + 'panel_flags.csv'); flags['ym'] = pd.PeriodIndex(pd.to_datetime(flags.ds), freq='M')
price = {(a, p): y for a, p, y in zip(panel.unique_id, panel.ym, panel.y)}
imputed = {(a, p) for a, p, f in zip(flags.unique_id, flags.ym, flags.imputed) if f}
F = pd.concat([V[V.model == 'm5_nofloor'], LF[LF.model.isin(['sarima', 'ecm'])][V.columns]], ignore_index=True)
F['o'] = pd.PeriodIndex(F.origin, freq='M')
p0 = np.array([price.get((a, o), np.nan) for a, o in zip(F.unique_id, F.o)])
tgt = [o + int(h) for o, h in zip(F.o, F.h)]
p1 = np.array([price.get((a, t), np.nan) for a, t in zip(F.unique_id, tgt)])
F['masked'] = [((a, o) in imputed) or ((a, t) in imputed) for a, o, t in zip(F.unique_id, F.o, tgt)]
F[QC] = np.sort(np.log(F[QC].to_numpy(float) / p0[:, None]), axis=1); F['y'] = np.log(p1 / p0)
F = F[['model', 'unique_id', 'o', 'h'] + QC + ['y', 'masked']]
F = F[F.o >= pd.Period('2010-01', 'M')]
F = SBM.recalibrate(F)
F = F[F.model.isin(MODELS)]
FK = {(m, a, o, int(h)): q for m, a, o, h, q in zip(F.model, F.unique_id, F.o, F.h, F[QC].to_numpy(float))}

# ---------------------------------------------------------------- support price in force at each harvest
SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year')
L_of = {int(y): float(v) for y, v in SP.support_price_rs40.items() if not np.isnan(v)}
L_of[2027] = L2027


def ce(V, g):
    return u_inv(u(V, g).mean(), g)


out = []
for s in range(2013, 2028):
    if s not in L_of:
        continue                                # 2025: no support price
    L = L_of[s]
    for lead, (lead_lab, origin) in LEADS.items():
        o = origin(s)
        h = (pd.Period(f'{s}-05', 'M') - o).n
        for m in MODELS:
            for a in SERIES:
                q = FK.get((m, a, o, h)); pz = price.get((a, o))
                if q is None or pz is None or np.isnan(q).any():
                    continue
                P = pz * np.exp(to100(q)[0])       # 100 equally likely May prices, rupees per 40 kg
                EP = P.mean(); med = pz * np.exp(q[9])
                pm = price.get((a, pd.Period(f'{s}-05', 'M')))
                if (a, pd.Period(f'{s}-05', 'M')) in imputed:
                    pm = None
                Vp, Vf = P / EP, np.maximum(P, L) / EP
                rec = dict(season=s, lead=lead, model=m, unique_id=a, city=a.split('_')[-1], origin=str(o), h=h, L=L,
                           P0=pz, EP=EP, median=med, p_below=100 * (P < L).mean(),
                           point=100 * max(L - med, 0) / EP, payment=100 * np.maximum(L - P, 0).mean() / EP,
                           transfer=100 * max(L - EP, 0) / EP, payment_rs=np.maximum(L - P, 0).mean(),
                           may_price=pm, realized=(100 * max(L - pm, 0) / pm) if pm else np.nan,
                           below=(float(pm < L) if pm else np.nan),
                           pit_lo=(float(np.log(pm / pz) < q[1]) if pm else np.nan), pit_hi=(float(np.log(pm / pz) > q[17]) if pm else np.nan))
                rec['insurance'] = rec['payment'] - rec['transfer']
                for g in GAMMAS:
                    rec[f'ce{g}'] = 100 * (ce(Vf, g) - ce(Vp, g))
                rec['risk_benefit'] = rec['ce2'] - rec['payment']     # value to the farmer beyond the expected payment (gamma 2)
                out.append(rec)
R = pd.DataFrame(out)
R.to_csv(B + 'support_price_value_rows.csv', index=False, float_format='%.6g')

# ---------------------------------------------------------------- Punjab (mean of Lahore and Multan), by harvest
cols = ['L', 'EP', 'p_below', 'point', 'payment', 'transfer', 'insurance', 'ce1', 'ce2', 'ce4', 'risk_benefit', 'payment_rs', 'realized', 'below']
PJ = R[R.unique_id.isin(PUNJAB)]
n_city = PJ.groupby(['model', 'lead', 'season']).city.nunique()
assert (n_city == 2).all(), n_city[n_city != 2]
A = PJ.groupby(['model', 'lead', 'season'])[cols].mean().reset_index()
A['regime'] = [('R1' if s <= 2023 else str(s)) for s in A.season]
A.to_csv(B + 'support_price_value.csv', index=False, float_format='%.6g')


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def by_season(m, lead):
    d = A[(A.model == m) & (A.lead == lead)].set_index('season')
    return {int(s): {c: r_(d.loc[s, c]) for c in cols} for s in d.index}


def brier(d):
    d = d.dropna(subset=['below'])
    bs = float(((d.p_below / 100 - d.below) ** 2).mean())
    base = d.below.mean(); ref = float(((base - d.below) ** 2).mean())
    return dict(n=int(len(d)), brier=r_(bs), brier_base_rate=r_(ref), base_rate=r_(base), mean_p=r_(d.p_below.mean() / 100))


K = {'main_model': MAIN, 'L2027': L2027, 'rebuild_max_abs_log_diff': rebuild_err, 'models': MODELS}
for m in MODELS:
    for lead in LEADS:
        d = A[(A.model == m) & (A.lead == lead)]
        past = d[d.season <= 2026]
        r1 = d[d.season <= 2023]
        K[f'{m}|{lead}'] = dict(
            by_season=by_season(m, lead),
            r1_mean={c: r_(r1[c].mean()) for c in ['p_below', 'point', 'payment', 'transfer', 'insurance', 'ce2', 'realized']},
            r1_n=int(len(r1)),
            n_point_zero=int((past.point <= 1e-9).sum()), n_payment_pos=int((past.payment > 0.05).sum()), n_harvests=int(len(past)),
            n_point_zero_payment_pos=int(((past.point <= 1e-9) & (past.payment > 0.05)).sum()),
            insurance_share=r_(past.insurance.sum() / past.payment.sum()),
            ce2_over_payment=r_(past.ce2.sum() / past.payment.sum()),
            mean_payment=r_(past.payment.mean()), mean_point=r_(past.point.mean()), mean_realized=r_(past.realized.mean()),
            mean_ce2=r_(past.ce2.mean()), n_realized_pos=int((past.realized > 0.05).sum()),
            r1_max_risk_benefit=r_(r1.risk_benefit.max()), r1_max_risk_benefit_season=int(r1.set_index('season').risk_benefit.idxmax()),
            r1_mean_payment_wo_2022_2023=r_(r1[~r1.season.isin([2022, 2023])].payment.mean()))
        dd = PJ[(PJ.model == m) & (PJ.lead == lead) & (PJ.season <= 2026)]
        K[f'{m}|{lead}']['check_punjab'] = dict(brier(dd), below10=r_(dd.pit_lo.mean()), above90=r_(dd.pit_hi.mean()))
        da = R[(R.model == m) & (R.lead == lead) & (R.season <= 2026)]
        K[f'{m}|{lead}']['check_all5'] = dict(brier(da), below10=r_(da.pit_lo.mean()), above90=r_(da.pit_hi.mean()))
# all five primary markets, main model: mean by harvest (check)
A5 = R[R.model == MAIN].groupby(['lead', 'season'])[['payment', 'insurance', 'ce2', 'realized']].mean()
K['all5_main'] = {f'{lead}|{int(s)}': {c: r_(A5.loc[(lead, s), c]) for c in A5.columns} for lead, s in A5.index}
# realized May prices and origin prices in Lahore and Multan, for the text
K['may_price'] = {int(s): {a.split('_')[-1]: r_(price.get((a, pd.Period(f'{s}-05', 'M'))), 1) for a in PUNJAB} for s in range(2013, 2027)}
K['origin_price_aug2026'] = {a.split('_')[-1]: r_(price.get((a, pd.Period('2026-08', 'M'))), 1) for a in PUNJAB}
# how much recalibration widened the main model's 80% interval for the May 2027 price (August 2026 origin, h = 9)
o26 = pd.Period('2026-08', 'M')
wr = [(FK[(MAIN, a, o26, 9)][17] - FK[(MAIN, a, o26, 9)][1]) / (FK[('m5_nofloor', a, o26, 9)][17] - FK[('m5_nofloor', a, o26, 9)][1]) for a in PUNJAB]
K['recal_width_ratio_aug2026'] = r_(np.mean(wr))
json.dump(K, open(B + 'support_price_value.json', 'w'), indent=1)

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('rebuild check, max |log diff|:', rebuild_err)
for m in [MAIN, 'sarima+R', 'ecm+R']:
    for lead in LEADS:
        print(f'\n=== {m}, {LEADS[lead][0]} (mean of Lahore and Multan) ===')
        print(A[(A.model == m) & (A.lead == lead)].set_index('season')[cols].round(1).to_string())
        kk = K[f'{m}|{lead}']
        print({k: kk[k] for k in ['n_harvests', 'n_point_zero', 'n_point_zero_payment_pos', 'insurance_share', 'ce2_over_payment', 'mean_payment', 'mean_realized']})
        print('checks Punjab:', kk['check_punjab'], '\nchecks all 5:', kk['check_all5'])
