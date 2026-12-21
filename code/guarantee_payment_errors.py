"""
Exploratory (added in v1.21, after an outside review of v1.20): how well did the forecasts predict what a support-price guarantee
would have paid?

A guarantee to buy at the floor K in May pays Y = max(K - P, 0) per 40 kg, where P is the May market price. Section 8 values it
with the forecast distribution, E[max(K - P, 0)]. Here the forecasts of that payment are compared with what it would have paid,
in rupees per 40 kg and on the same rows, with simpler forecasts of the same payment:
  dist        E[max(K - P, 0)] over the forecast distribution (100 equally likely prices; as in support_price_value.py)
  median      max(K - median, 0), the single-number forecast
  mean        max(K - E[P], 0), the expected price treated as certain
  zero        no payment
  past        K x the average payment share max(K' - P', 0) / K' of earlier harvests (both cities, harvests from 2007 on that
              had a support price and whose May price was known at the forecast date), a forecast that needs no model
Main sample: M5 without its floor, recalibrated (the main model of Section 8), Lahore and Multan, the 13 harvests 2013-2024 and
2026 with a support price (2025 had none), forecasts made in August (nine months ahead), November (six) and April (one).
Two strikes:
  final       K = the support price finally set for the harvest (retrospective; as in Section 8)
  known       K = the floor known when the forecast was made, by the rule M5 uses (benchmark_local.floor_for): the floor of the
              current marketing season, which before 2024 is the previous harvest's floor in August and November and the
              harvest's own floor in April; no floor (K missing, the row left out) where none was known, as in August 2025
              The payment is then evaluated at the same strike: a guarantee fixed when the forecast is made.
Measures by lead: mean forecast and mean payment, bias, root mean squared error (RMSE) in rupees and as a percent of the
strike, leave-one-harvest-out (both cities of one harvest) for the distribution against the median, and a harvest-level
sign-flip test of the squared-error difference (13 harvests). The chance of a payment: Brier score of P(P < K) against a
constant equal to the frequency in the evaluation sample (as in Section 8) and against the frequency in earlier harvests only.
Checks: the other models of Section 8 (SARIMA+R, ECM+R, M5 without its floor as issued) and all five primary markets.
Outputs: results/guarantee_payment_errors.json, results/guarantee_payment_errors_rows.csv
"""
import itertools
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import floor_forecasts
from decisions_v3 import to100
from floor_forecasts import MAIN, MODELS, PUNJAB, SERIES
from paths import COMPILED, RESULTS

B = RESULTS
LEADS = {'aug': lambda s: pd.Period(f'{s - 1}-08', 'M'), 'nov': lambda s: pd.Period(f'{s - 1}-11', 'M'),
         'apr': lambda s: pd.Period(f'{s}-04', 'M')}
HARVESTS = [s for s in range(2013, 2027) if s != 2025]
WARMUP_FROM = 2007


def signflip_two(x):
    """Two-sided exact sign-flip p-value for a mean of zero."""
    x = np.asarray(x, float); sg = np.array(list(itertools.product([-1.0, 1.0], repeat=len(x))))
    return float((np.abs((sg * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())


def main():
    FF = floor_forecasts.build()
    FK, price, imputed = FF['FK'], FF['price'], FF['imputed']
    SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year').support_price_rs40
    L_of = {int(y): float(v) for y, v in SP.items() if not np.isnan(v)}

    def may_price(a, s):
        k = (a, pd.Period(f'{s}-05', 'M'))
        return None if k in imputed or k not in price else float(price[k])

    rows = []
    for s in HARVESTS:
        for lead, origin in LEADS.items():
            o = origin(s); h = (pd.Period(f'{s}-05', 'M') - o).n
            Kk = BL.floor_for(o, pd.Period(f'{s}-05', 'M'))[0]
            for strike, K in [('final', L_of[s]), ('known', Kk)]:
                if K is None or np.isnan(K):
                    continue
                past = [(max(K2 - pm, 0) / K2, float(pm < K2)) for s2 in range(WARMUP_FROM, s) if s2 in L_of and pd.Period(f'{s2}-05', 'M') <= o
                        for a2 in PUNJAB for K2 in [L_of[s2]] for pm in [may_price(a2, s2)] if pm is not None]
                share, freq = (np.mean([x[0] for x in past]), np.mean([x[1] for x in past])) if past else (np.nan, np.nan)
                for m in MODELS:
                    for a in SERIES:
                        q = FK.get((m, a, o, h)); pz = price.get((a, o)); pm = may_price(a, s)
                        if q is None or pz is None or pm is None or np.isnan(q).any():
                            continue
                        P = pz * np.exp(to100(q)[0]); med = pz * np.exp(q[9])
                        rows.append(dict(strike=strike, lead=lead, model=m, unique_id=a, season=s, origin=str(o), K=K, may_price=pm,
                                         y=max(K - pm, 0), below=float(pm < K), dist=float(np.maximum(K - P, 0).mean()),
                                         median=max(K - med, 0), mean=max(K - P.mean(), 0), zero=0.0, past=K * share,
                                         p=float((P < K).mean()), p_past=freq, n_past=len(past)))
    X = pd.DataFrame(rows)
    X.to_csv(B + 'guarantee_payment_errors_rows.csv', index=False, float_format='%.6g')

    # check against Section 8: at the final strike the distribution's forecast equals payment_rs of support_price_value_rows.csv
    SV = pd.read_csv(B + 'support_price_value_rows.csv')
    chk = X[X.strike == 'final'].merge(SV[['season', 'lead', 'model', 'unique_id', 'payment_rs', 'p_below']], on=['season', 'lead', 'model', 'unique_id'])
    assert len(chk) == len(X[X.strike == 'final']) and (chk.dist - chk.payment_rs).abs().max() < 0.01 * chk.payment_rs.abs().max() + 1e-3
    assert (100 * chk.p - chk.p_below).abs().max() < 1e-3

    METHODS = ['dist', 'median', 'mean', 'zero', 'past']
    out = {'main_model': MAIN, 'harvests': HARVESTS, 'warmup_from': WARMUP_FROM, 'methods': METHODS, 'tables': {}}

    def summarise(d):
        r = {'n': int(len(d)), 'n_harvests': int(d.season.nunique()), 'n_paid': int((d.y > 0).sum()), 'mean_paid': float(d.y.mean())}
        for mth in METHODS:
            e = d[mth] - d.y
            r[mth] = dict(mean=float(d[mth].mean()), bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
                          rmse_pct_of_strike=float(np.sqrt(((100 * e / d.K) ** 2).mean())))
        # leave one harvest out (both cities), distribution against median
        lo = []
        for s in sorted(d.season.unique()):
            k = d[d.season != s]
            lo.append((int(s), float(np.sqrt(((k.dist - k.y) ** 2).mean())), float(np.sqrt(((k['median'] - k.y) ** 2).mean()))))
        r['loo'] = {str(s): dict(dist=a, median=b) for s, a, b in lo}
        r['loo_dist_better'] = int(sum(a < b for _, a, b in lo))
        hd = d.assign(sq=(d.dist - d.y) ** 2 - (d['median'] - d.y) ** 2).groupby('season').sq.mean()
        r['harvest_sqerr_diff_mean'] = float(hd.mean()); r['harvest_sqerr_diff_p_two_sided'] = signflip_two(hd.to_numpy())
        r['harvest_dist_better'] = int((hd < 0).sum()); r['harvest_median_better'] = int((hd > 0).sum())
        bs = float(((d.p - d.below) ** 2).mean()); f_in = d.below.mean()
        r['brier'] = dict(model=bs, constant_in_sample=float(((f_in - d.below) ** 2).mean()), in_sample_frequency=float(f_in),
                          constant_past=float(((d.p_past - d.below) ** 2).mean()), n_events=int(d.below.sum()))
        return r

    for strike in ['final', 'known']:
        for m in MODELS:
            for panel, series in [('punjab', PUNJAB), ('all5', SERIES)]:
                for lead in LEADS:
                    d = X[(X.strike == strike) & (X.model == m) & (X.unique_id.isin(series)) & (X.lead == lead)]
                    if len(d):
                        out['tables'][f'{strike}|{m}|{panel}|{lead}'] = summarise(d)
    main_t = {lead: out['tables'][f'final|{MAIN}|punjab|{lead}'] for lead in LEADS}
    assert all(t['n'] == 26 and t['n_harvests'] == 13 for t in main_t.values()), {k: (t['n'], t['n_harvests']) for k, t in main_t.items()}
    json.dump(out, open(B + 'guarantee_payment_errors.json', 'w'), indent=1)
    for strike in ['final', 'known']:
        print(f'=== strike {strike}, {MAIN}, Lahore and Multan (Rs per 40 kg)')
        for lead in LEADS:
            t = out['tables'].get(f'{strike}|{MAIN}|punjab|{lead}')
            if t is None:
                continue
            print(f"{lead}: n {t['n']} ({t['n_harvests']} harvests, {t['n_paid']} paid), mean paid {t['mean_paid']:.2f} | " +
                  ' | '.join(f"{mth} mean {t[mth]['mean']:.1f} rmse {t[mth]['rmse']:.1f} ({t[mth]['rmse_pct_of_strike']:.2f}%)" for mth in METHODS) +
                  f" | loo dist better {t['loo_dist_better']}/{t['n_harvests']}, harvests dist/median better {t['harvest_dist_better']}/{t['harvest_median_better']}, p {t['harvest_sqerr_diff_p_two_sided']:.3f}"
                  f" | Brier {t['brier']['model']:.3f} vs in-sample {t['brier']['constant_in_sample']:.3f}, past-only {t['brier']['constant_past']:.3f}")


if __name__ == '__main__':
    main()
