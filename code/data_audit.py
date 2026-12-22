"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 3, before it was run): the data behind the decisions.

  results/data_audit_months.csv    one row per series and month: source value and unit, value used, flags, use in the study
  results/data_audit_seasons.csv   one row per market-season of the primary panel: repeated and imputed sale months next to the
                                   sale months of the median, the recalibrated distribution and the recent errors
  results/data_corrections.csv     every corrected value (the 2024-25 row of the official wholesale table)
  results/data_audit.json          whether a second series of the same city was also flat in the months with repeated prices; the four
                                   markets with full history, all five markets from 2018, and the ensemble with LightGBM and the
                                   quantile forest trained without the derived Lahore-Multan average
Publication dates: neither WFP, FAO nor the yearbooks print the date on which a monthly value was first published; the column says
'unknown'. DeepAR and the Temporal Fusion Transformer were also trained with the derived series, on a GPU, and are not retrained here.
Usage: python code/data_audit.py [--reuse]   (--reuse: keep results/no_average_forecasts.csv.gz)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import rebuild_ways as RW
import score_benchmark as SB
from paths import DERIVED, RAW, RESULTS

KEY = ['unique_id', 'season']


def months():
    P = pd.read_csv(DERIVED + 'colab_panel.csv'); F = pd.read_csv(DERIVED + 'panel_flags.csv')
    P = P.merge(F, on=['unique_id', 'ds']); P['month'] = P.ds.str[:7]
    w = pd.read_csv(RAW + 'wfp_food_prices_pak.csv', parse_dates=['date']); w = w[(w.commodity == 'Wheat') & (w.pricetype == 'Retail')]
    wfp = {(f'wfp_wheat_{m}', d.strftime('%Y-%m')): (v, d.strftime('%Y-%m-%d')) for m, d, v in zip(w.market, w.date, w.price)}
    b = pd.read_csv(DERIVED + 'pbs_wholesale_wheat.csv'); b['note'] = b.note.fillna('')
    pbs = {(f'pbs_whsl_{m}', t): (v, e, n) for m, t, v, e, n in zip(b.market, b.month, b.rs40, b.edition, b.note)}
    rows = []
    for u, d in P.groupby('unique_id'):
        d = d.sort_values('month'); prev = None
        for t, y, imp in zip(d.month, d.y, d.imputed):
            corr, src, unit, value, dated = False, '', '', None, 'unknown'
            if u == 'wfp_wheat_Punjab':
                src, unit, value = 'mean of Lahore and Multan', 'Rs per 40 kg', y
            elif u.startswith('wfp'):
                v = wfp.get((u, t)); src, unit = 'WFP food prices, retail wheat', 'Rs per kg'
                value, dated = (v[0], f'unknown (price dated {v[1]})') if v else (None, 'unknown')
                assert v is None or abs(v[0] * 40 - y) < 5e-3, (u, t)
            elif u.startswith('fao'):
                src, unit, value = 'FAO GIEWS FPMA, retail flour', 'Rs per kg', round(y / 40, 4)
            else:
                v, e, n = pbs.get((u, t), (np.nan, '', '')); corr = bool(n); src = f'Agricultural Statistics of Pakistan, {e} edition, Table 145'
                unit = 'Rs per 100 kg (printed as per 40 kg)' if corr else 'Rs per 40 kg'; value = None if pd.isna(v) else round(v * (2.5 if corr else 1), 3)
                assert pd.isna(v) or abs(v - y) < 5e-3, (u, t)
            yr, mo = int(t[:4]), int(t[5:]); s = yr if mo >= 5 else yr - 1
            use = ['training']
            if u in DV.PRIMARY and 2013 <= s <= 2025 and (mo >= 5 or mo == 1):
                use += ['sale month'] + (['decision month'] if mo >= 5 else [])
            rows.append((u, t, src, unit, value, dated, y, bool(imp), prev is not None and abs(y - prev) < 1e-9, corr, '; '.join(use)))
            prev = y
    return pd.DataFrame(rows, columns=['series', 'month', 'source', 'source_unit', 'source_value', 'publication_date', 'value_used_rs40', 'imputed', 'same_as_previous_month', 'corrected', 'use'])


def pair(X, a, b, stat):
    f = (lambda v: 100 * v.mean()) if stat == 'mean' else (lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), 2).mean(), 2))
    x = X[X.way == a].groupby('season').V_B.apply(f) - X[X.way == b].groupby('season').V_B.apply(f)
    return x.where(x.abs() > 1e-6, 0.0)


def summary(X):
    out = {'market_seasons': int((X.way == 'median').sum())}
    for lab, (a, b) in {'recal - median': ('recal', 'median'), 'pr36 - median': ('pr36', 'median'), 'pr36 - recal': ('pr36', 'recal')}.items():
        ka, kb = [X[X.way == w].set_index(KEY).k_B.sort_index() for w in (a, b)]
        out[lab] = {'same_month': int((ka == kb).sum())}
        for st in ('mean', 'ce'):
            x = pair(X, a, b, st); d = PT.describe(x.to_numpy(), list(x.index), 1.0)
            out[lab][st] = {k: d[k] for k in ('mean', 'ci90', 'p_greater', 'positive', 'negative', 'zero')}
    for w in X.way.unique():
        d = X[X.way == w]; out[f'below cost|{w}'] = int((d.V_SF < d.b - 1e-12).sum())
    return out


def repeat_check(M):
    """Are repeated WFP grain prices genuine? In the months from January 2013 in which a city's grain price repeats the month before,
    how much did a second series of the same city move (official wholesale grain; retail flour), against all other months?"""
    v = M[M.month >= '2012-12'].pivot(index='month', columns='series', values='value_used_rs40'); rep = M[M.month >= '2012-12'].pivot(index='month', columns='series', values='same_as_previous_month')
    out = {}
    for lab, pre in (('official wholesale', 'pbs_whsl_'), ('retail flour', 'fao_flour_')):
        a, b = [], []
        for u in DV.PRIMARY:
            w = pre + u.split('_')[-1]
            if w not in v:
                continue
            ch = (v[w] / v[w].shift(1) - 1).abs() * 100; ok = ch.notna() & v[u].notna() & v[u].shift(1).notna(); f = rep[u].fillna(False).astype(bool)
            a += list(ch[ok & f]); b += list(ch[ok & ~f])
        a, b = np.array(a), np.array(b)
        out[lab] = dict(cities=[u.split('_')[-1] for u in DV.PRIMARY if pre + u.split('_')[-1] in v], months_repeated=len(a), median_change_repeated_pct=float(np.median(a)), below_1pct_repeated_pct=100 * float((a < 1).mean()),
                        months_other=len(b), median_change_other_pct=float(np.median(b)), below_1pct_other_pct=100 * float((b < 1).mean()))
    return out


def main():
    M = months(); M.to_csv(RESULTS + 'data_audit_months.csv', index=False)
    c = M[M.corrected].copy(); page = '229-230 of the 2024-25 edition'
    c = c.assign(page=page, reason='the 2024-25 row is about 2.5 times the 2023-24 level in every market while retail prices did not jump; it matches rupees per 100 kg', correction='divided by 2.5')
    c[['series', 'month', 'source', 'page', 'source_value', 'source_unit', 'correction', 'value_used_rs40', 'reason']].to_csv(RESULTS + 'data_corrections.csv', index=False)

    W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz')
    k = W.pivot(index=KEY, columns='way', values=['k_B', 'V_B', 'k_SF']); rows = []
    Z = M.set_index(['series', 'month'])
    for (u, s) in k.index:
        t = [str(pd.Period(f'{s}-05', 'M') + i) for i in range(9)]; z = Z.loc[[(u, x) for x in t]]
        rep = [x for x, f in zip(t[1:], z.same_as_previous_month[1:]) if f]                       # repeats inside the selling window
        kk = {w: int(k.loc[(u, s), ('k_B', w)]) for w in ('median', 'recal', 'pr36')}
        rows.append((u, s, len(rep), ' '.join(rep), int(z.imputed.sum()), kk['median'], kk['recal'], kk['pr36'], kk['recal'] != kk['median'], kk['pr36'] != kk['recal'],
                     any(t[i] in rep for i in (kk['median'], kk['recal'])), 100 * (k.loc[(u, s), ('V_B', 'recal')] - k.loc[(u, s), ('V_B', 'median')]), 100 * (k.loc[(u, s), ('V_B', 'pr36')] - k.loc[(u, s), ('V_B', 'recal')])))
    S = pd.DataFrame(rows, columns=['market', 'season', 'repeated_sale_months', 'which', 'imputed_sale_months', 'k_median', 'k_recal', 'k_recent', 'h1_switch', 'recent_differs_from_recal', 'sold_in_a_repeated_month', 'h1_diff_pp', 'recent_minus_recal_pp'])
    S.to_csv(RESULTS + 'data_audit_seasons.csv', index=False, float_format='%.4f')

    J = {'panel': {u: dict(months=int(len(d)), imputed=int(d.imputed.sum()), repeated=int(d.same_as_previous_month.sum()), corrected=int(d.corrected.sum())) for u, d in M.groupby('series')},
         'market_seasons': dict(n=len(S), with_repeats=int((S.repeated_sale_months > 0).sum()), with_imputed=int((S.imputed_sale_months > 0).sum()), h1_switches=int(S.h1_switch.sum()),
                                h1_switches_with_repeats=int((S.h1_switch & (S.repeated_sale_months > 0)).sum()), h1_switches_sold_in_repeated_month=int((S.h1_switch & S.sold_in_a_repeated_month).sum()),
                                recent_vs_recal=int(S.recent_differs_from_recal.sum()), recent_vs_recal_with_repeats=int((S.recent_differs_from_recal & (S.repeated_sale_months > 0)).sum()))}
    J['repeat_check'] = repeat_check(M)
    X = W.copy()
    J['subsets'] = {'all': summary(X), 'four markets, 2013-2025 (without Quetta)': summary(X[X.unique_id != 'wfp_wheat_Quetta']), 'five markets, 2018-2025': summary(X[X.season >= 2018]),
                    'without repeated sale months': summary(X.merge(S[S.repeated_sale_months == 0][['market', 'season']].rename(columns={'market': 'unique_id'}), on=KEY))}

    # ---- LightGBM and the quantile forest without the derived series
    D, price, pol = DV.load(); F = SB.load()
    RW.check(RW.sales(RW.quantiles(F), price, pol)); print('stored decisions reproduced', flush=True)
    path = RESULTS + 'no_average_forecasts.csv.gz'
    if '--reuse' not in sys.argv or not os.path.exists(path):
        import benchmark_local as BL
        BL.SERIES = [u for u in BL.SERIES if u != 'wfp_wheat_Punjab']
        N = pd.DataFrame(BL.run_global(), columns=['model', 'unique_id', 'origin', 'h'] + DV.QC)
        N.to_csv(path, index=False, compression='gzip', float_format='%.3f')
    N = pd.read_csv(path); N['o'] = pd.PeriodIndex(N.origin, freq='M')
    p0 = np.array([price[(u, o)] for u, o in zip(N.unique_id, N.o)])
    N[DV.QC] = np.sort(np.log(N[DV.QC].to_numpy(float) / p0[:, None]), axis=1)
    old = F[F.model.isin(['lgbm', 'qrf']) & F.unique_id.isin(DV.PRIMARY)]
    new = old[['model', 'unique_id', 'o', 'h', 'y', 'masked']].merge(N[['model', 'unique_id', 'o', 'h'] + DV.QC], on=['model', 'unique_id', 'o', 'h'], how='left')
    assert len(new) == len(old) and new[DV.QC].notna().all().all()
    G = pd.concat([F[~F.index.isin(old.index)], new[F.columns]], ignore_index=True)
    Xn = RW.sales(RW.quantiles(G), price, pol); J['without the Lahore-Multan average'] = summary(Xn)
    a, b = Xn.set_index(['way'] + KEY).k_B.sort_index(), W[W.way != 'mean'].set_index(['way'] + KEY).k_B.sort_index()
    J['without the Lahore-Multan average']['changed_sale_months'] = {w: int((a.loc[w] != b.loc[w]).sum()) for w in Xn.way.unique()}

    def qs(H, m):
        d = H[(H.model == m) & H.unique_id.isin(DV.PRIMARY) & ~H.masked & H.y.notna()]; d = d[(d.o >= pd.Period('2013-04', 'M')) & (d.o <= pd.Period('2026-03', 'M'))]
        e = d.y.to_numpy()[:, None] - d[DV.QC].to_numpy(); q = 2 * np.maximum(DV.QL * e, (DV.QL - 1) * e).mean(1)
        return float(pd.Series(q).groupby(np.array([SB.season_of(o) for o in d.o])).mean().mean())
    J['quantile_score'] = {m: {'stored': qs(F if m != 'ens' else SB.add_ensemble(F), m), 'without': qs(G if m != 'ens' else SB.add_ensemble(G), m)} for m in ('lgbm', 'qrf', 'ens')}
    json.dump(J, open(RESULTS + 'data_audit.json', 'w'), indent=1)
    print(json.dumps(J['market_seasons'])); print(S[S.h1_switch].to_string(index=False))
    for lab, v in {**J['subsets'], 'without the Lahore-Multan average': J['without the Lahore-Multan average']}.items():
        print(f"== {lab} ({v['market_seasons']})", {a: (v[a]['same_month'], *[f"{st} {v[a][st]['mean']:+.2f} ({v[a][st]['ci90'][0]:+.2f} to {v[a][st]['ci90'][1]:+.2f})" for st in ('mean', 'ce')]) for a in v if ' - ' in a}, {a: b for a, b in v.items() if a.startswith('below')})
    print(J['without the Lahore-Multan average']['changed_sale_months'], J['quantile_score'])


if __name__ == '__main__':
    main()
