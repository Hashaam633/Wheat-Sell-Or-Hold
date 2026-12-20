"""
M5's world-price pull split into its exchange-rate part and its dollar wheat-price part (exploratory, v1.20; listed in
Table 6 as not in the plan). Prompted by an outside review of v1.19, which asked whether M5 works because it tracks the
rupee rather than world wheat prices: when the rupee falls, the world price in rupees jumps at once, while the domestic
price adjusts with a lag, so a pull toward the world price in rupees could be a forecast of exchange-rate pass-through.

M5 (benchmark_local.m_m5) pulls the SARIMA forecast by h * beta * (g_o - mean g), with g_o the log domestic price at the
origin minus the log world price in rupees in the month before. That world price is the US hard red winter price in
dollars times the exchange rate (rupees per dollar), both of the month before (world_hrw_rs40 = hrw_usd * fx_avg * 0.04,
checked below), so the gap is the difference of two prices in dollars:
    g_o - mean g = x_dom + x_world,   x_dom   = D_o - mean D,   D_o = log domestic price - log exchange rate,
                                      x_world = -(W_o - mean W), W_o = log US HRW price in dollars,
with the means taken over the same months as M5's mean gap (every month up to the April cutoff). A depreciation of the
rupee lowers D_o at once; a rise in world wheat prices raises W_o. Each variant is rebuilt from the stored SARIMA
forecasts exactly as M5 (slope re-estimated every April by least squares without intercept on the same rows, the same
support-price floor and reach, recalibration, scored rows and decision rule B with the base costs):
    m5_dom   : pull on x_dom only (the dollar world price held at its training mean);
    m5_world : pull on x_world only (the domestic price in dollars held at its training mean);
    m5_two   : both, with separate slopes (M5 sets the two slopes equal).
If M5's gain came from the exchange rate, m5_dom would keep it and m5_world would lose it. With the two slopes forced
equal the code is M5 to the last digit (checked below).

Also, for each season's May origin on the primary panel (mean of the markets): the gap's deviation from its training mean
split into x_dom and x_world, and the change in the gap over the 12 months before May split into the change in the
domestic price, in the exchange rate and in the dollar world price.

Outputs (results/): m5_fx_forecasts.csv.gz, m5_fx_slopes.csv, m5_fx_scores.csv, m5_fx_season_qs.csv,
m5_fx_decisions.csv, m5_fx_tests.csv, m5_fx_may_gap.csv, m5_fx.json
"""
import itertools
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import score_benchmark as SBM
from decisions_v3 import build_cases, to100, u, u_inv, decide, tier, GAMMAS, COSTS, load as load_dec
from paths import RESULTS

B = RESULTS
QC = SBM.QC; H = BL.H
VARIANTS = ['m5_dom', 'm5_world', 'm5_two']
MP = BL.MP
LFX1 = np.log(MP['fx_avg']).shift(1)                       # last month's exchange rate (rupees per dollar)
LHRW1 = np.log(MP['wb_wheat_us_hrw_usd_mt']).shift(1)      # last month's US HRW price in dollars per tonne
IDENT = float(np.nanmax(np.abs((LHRW1 + LFX1 + np.log(0.04)) - BL.LW1)))   # LW1 = log of the world price in rupees per 40 kg


def components(s):
    """D (domestic price in dollars) and W (dollar world price), on the months where M5's gap exists."""
    gap = (s - BL.LW1.reindex(s.index)).dropna()
    D = (s - LFX1.reindex(s.index)).reindex(gap.index)
    W = LHRW1.reindex(gap.index)
    return gap, D, W


def m5_split(s, cut, origins, uid, sar, diag=None):
    """benchmark_local.m_m5 with the pull rebuilt from the two parts of the gap. Returns M5 itself (slopes forced equal,
    for the check) and the three variants."""
    tr = s.loc[:cut]
    gap, D, W = components(s)
    gbar, Dbar, Wbar = gap.loc[:cut].mean(), D.loc[:cut].mean(), W.loc[:cut].mean()
    rows = []
    for h in range(1, H + 1):
        c = BL.changes(tr, h); c = c[c.index + h <= cut]
        mm = c.groupby(c.index.month).transform('mean')
        ex = ((c - mm) / h)
        rows.append(pd.DataFrame({'ex': ex.values, 'g': gap.reindex(c.index).values,
                                  'd': D.reindex(c.index).values, 'w': W.reindex(c.index).values}))
    R = pd.concat(rows).dropna()
    xg = R.g - gbar; xd = R.d - Dbar; xw = -(R.w - Wbar)
    split_err = float(np.abs((xd + xw) - xg).max())          # the two parts add up to M5's regressor
    beta = float((xg * R.ex).sum() / (xg ** 2).sum())
    b_dom = float((xd * R.ex).sum() / (xd ** 2).sum())
    b_world = float((xw * R.ex).sum() / (xw ** 2).sum())
    XtX = np.array([[(xd ** 2).sum(), (xd * xw).sum()], [(xd * xw).sum(), (xw ** 2).sum()]])
    b_two = np.linalg.solve(XtX, np.array([(xd * R.ex).sum(), (xw * R.ex).sum()]))
    if diag is not None:
        diag.append(dict(unique_id=uid, cut=str(cut), beta_m5=beta, beta_dom=b_dom, beta_world=b_world,
                         beta_two_dom=float(b_two[0]), beta_two_world=float(b_two[1]), n_rows=len(R),
                         corr_parts=float(np.corrcoef(xd, xw)[0, 1]), split_err=split_err))
    grain = not uid.startswith('fao_flour')
    if grain:
        rat = []
        for o in tr.index:
            F, q = BL.floor_state(o)
            if q == 1.0 and not np.isnan(F):
                rat.append(np.exp(tr[o]) / F)
        f = np.percentile(rat, 5) if len(rat) > 12 else 0.95
    out = {k: {} for k in ['m5_full'] + VARIANTS}
    for o in origins:
        od = D.get(o, Dbar) - Dbar; ow = -(W.get(o, Wbar) - Wbar); og = gap.get(o, gbar) - gbar
        hh = np.arange(1, H + 1)
        shifts = {'m5_full': beta * og, 'm5_dom': b_dom * od, 'm5_world': b_world * ow, 'm5_two': b_two[0] * od + b_two[1] * ow}
        for k, sh in shifts.items():
            Q = sar[o].copy() + (hh * sh)[:, None]
            if grain:
                new = []
                for i in range(H):
                    F, q = BL.floor_for(o, o + i + 1)
                    new.append(BL._mix_floor(Q[i], np.log(f * F) - s[o], q) if (q > 0 and not np.isnan(F)) else Q[i])
                Q = np.vstack(new)
            out[k][o] = Q
    return out


def ce(v, g):
    return 100 * (u_inv(u(np.asarray(v), g).mean(), g) - 1)


def signflip(x):
    x = np.asarray(x); sg = np.array(list(itertools.product([-1.0, 1.0], repeat=len(x))))
    return float(((sg * x).mean(1) >= x.mean() - 1e-12).mean())


if __name__ == '__main__':
    assert IDENT < 1e-9, IDENT                       # the world price in rupees is the dollar price times the exchange rate
    # ------------------------------------------------------------ forecasts: M5 rebuilt (check) and the three variants
    LF = pd.read_csv(B + 'local_forecasts.csv.gz')
    LF = LF[LF.model.isin(['sarima', 'm5'])].copy()
    LF['o'] = pd.PeriodIndex(LF.origin, freq='M')
    rows, diag = [], []
    exact = 0.0
    for uid, g in LF[LF.model == 'sarima'].groupby('unique_id'):
        s = BL.LOGP[uid]
        g = g.sort_values(['o', 'h'])
        for cut, gc in g.groupby(g.o.map(lambda p: pd.Period(f'{BL.season_of(p)}-04', 'M'))):
            sar = {o: np.log(go[QC].to_numpy(float)) - s[o] for o, go in gc.groupby('o') if len(go) == H}
            orgs = sorted(sar)
            ref = BL.m_m5(s, cut, orgs, uid, sar, use_gap=True, use_floor=True)
            res = m5_split(s, cut, orgs, uid, sar, diag=diag)
            exact = max(exact, max(float(np.abs(res['m5_full'][o] - ref[o]).max()) for o in orgs))
            for name in ['m5_full'] + VARIANTS:
                for o, Q in res[name].items():
                    lvl = np.exp(s[o] + np.sort(Q, axis=1))
                    for h in range(H):
                        rows.append((name, uid, str(o), h + 1, *lvl[h]))
    assert exact < 1e-9, exact                       # the gap rebuilt from its two parts gives M5's forecasts
    V = pd.DataFrame(rows, columns=['model', 'unique_id', 'origin', 'h'] + QC)
    chk = V[V.model == 'm5_full'].merge(LF[LF.model == 'm5'][['unique_id', 'origin', 'h'] + QC], on=['unique_id', 'origin', 'h'], suffixes=('', '_st'))
    rebuild_err = float(np.abs(np.log(chk[QC].to_numpy(float) / chk[[c + '_st' for c in QC]].to_numpy(float))).max())
    assert rebuild_err < 1e-5 and len(chk) == (LF.model == 'm5').sum(), rebuild_err
    V = V[V.model.isin(VARIANTS)]
    V.to_csv(B + 'm5_fx_forecasts.csv.gz', index=False, compression='gzip', float_format='%.6g')
    Dg = pd.DataFrame(diag)
    assert Dg.split_err.max() < 1e-8, Dg.split_err.max()
    Dg.to_csv(B + 'm5_fx_slopes.csv', index=False, float_format='%.6g')

    # ------------------------------------------------------------ scores on the same comparable rows as the main benchmark
    panel = pd.read_csv(BL.DERIVED + 'colab_panel.csv'); panel['ym'] = pd.PeriodIndex(pd.to_datetime(panel.ds), freq='M')
    flags = pd.read_csv(BL.DERIVED + 'panel_flags.csv'); flags['ym'] = pd.PeriodIndex(pd.to_datetime(flags.ds), freq='M')
    price = {(a, p): y for a, p, y in zip(panel.unique_id, panel.ym, panel.y)}
    imputed = {(a, p) for a, p, f in zip(flags.unique_id, flags.ym, flags.imputed) if f}
    F = pd.concat([V, LF[V.columns]], ignore_index=True)
    F['o'] = pd.PeriodIndex(F.origin, freq='M')
    p0 = np.array([price.get((a, o), np.nan) for a, o in zip(F.unique_id, F.o)])
    tgt = [o + int(h) for o, h in zip(F.o, F.h)]
    p1 = np.array([price.get((a, t), np.nan) for a, t in zip(F.unique_id, tgt)])
    F['masked'] = [((a, o) in imputed) or ((a, t) in imputed) for a, o, t in zip(F.unique_id, F.o, tgt)]
    F[QC] = np.sort(np.log(F[QC].to_numpy(float) / p0[:, None]), axis=1); F['y'] = np.log(p1 / p0)
    F = F[['model', 'unique_id', 'o', 'h'] + QC + ['y', 'masked']]
    F = F[F.o >= pd.Period('2010-01', 'M')]
    F = SBM.recalibrate(F)
    F = F[~F.masked & F.y.notna() & (F.o >= pd.Period('2013-04', 'M'))].copy()
    F = SBM.score(F)
    F['season'] = [SBM.season_of(o) for o in F.o]; F['regime'] = [SBM.regime_of(o) for o in F.o]; F['tier'] = [SBM.tier(a) for a in F.unique_id]
    keys = pd.read_csv(B + 'scored_rows.csv.gz', usecols=['model', 'unique_id', 'o', 'h'])
    keys = keys[keys.model == 'm5'][['unique_id', 'o', 'h']]; keys['o'] = pd.PeriodIndex(keys.o, freq='M')
    F = F.merge(keys, on=['unique_id', 'o', 'h'])
    S = F[F.season <= 2025].groupby(['tier', 'model']).agg(qs=('qs', 'mean'), cov80=('cov80', 'mean'), n=('qs', 'size')).reset_index()
    S.to_csv(B + 'm5_fx_scores.csv', index=False, float_format='%.10g')
    SR = F[F.tier == 'primary'].groupby(['model', 'regime']).agg(qs=('qs', 'mean'), n=('qs', 'size')).reset_index()
    SQ = F[(F.tier == 'primary') & (F.season <= 2025)].groupby(['model', 'season']).qs.mean().unstack(0)
    SQ.to_csv(B + 'm5_fx_season_qs.csv', float_format='%.10g')

    # ------------------------------------------------------------ decisions (rule B, base costs), as in m5_trade.py
    dq = F[[o.month in range(5, 13) and h <= 13 - o.month for o, h in zip(F.o, F.h)]][['model', 'unique_id', 'o', 'h'] + QC].copy()
    _, price_d, pol = load_dec()
    cases = build_cases(dq, price_d)
    spread, lam = COSTS['base']
    drows = []
    for (m, uid, s), (R, Fq) in cases.items():
        if not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        DIST = {'point': {km: np.exp(Fq[km][:, 9:10]) for km in Fq}, 'prob': {km: np.exp(to100(Fq[km])) for km in Fq}}
        for gm in GAMMAS:
            for form in ['point', 'prob']:
                Vv, k = decide(R, DIST, gm, r, lam, form, 'B', 8)
                drows.append((m, form, gm, uid, tier(uid), s, Vv, k))
    Dd = pd.DataFrame(drows, columns=['model', 'form', 'gamma', 'unique_id', 'tier', 'season', 'V', 'k'])
    Dd.to_csv(B + 'm5_fx_decisions.csv', index=False, float_format='%.8f')

    tests = []
    for trr in ['primary', 'validation', 'robustness']:
        for gm in [2, 0, 4]:
            d = Dd[(Dd.tier == trr) & (Dd.gamma == gm) & (Dd.form == 'prob')]
            sc = {m: d[d.model == m].groupby('season').V.apply(lambda v: ce(v, gm)) for m in d.model.unique()}
            for a in VARIANTS:
                for b in ['sarima', 'm5']:
                    for suf in ['', '+R']:
                        x = (sc[a + suf] - sc[b + suf]).dropna()
                        tests.append(dict(tier=trr, gamma=gm, contrast=f'{a}{suf} - {b}{suf}', seasons=len(x), mean_diff_pp=x.mean(),
                                          p_one_sided=signflip(x), p_other_side=signflip(-x), wins=int((x > 1e-9).sum()),
                                          losses=int((x < -1e-9).sum()), **{f'd{y}': x.get(y, np.nan) for y in range(2013, 2026)}))
            x = (sc['m5'] - sc['sarima']).dropna()
            tests.append(dict(tier=trr, gamma=gm, contrast='m5 - sarima', seasons=len(x), mean_diff_pp=x.mean(), p_one_sided=signflip(x),
                              p_other_side=signflip(-x), wins=int((x > 1e-9).sum()), losses=int((x < -1e-9).sum()),
                              **{f'd{y}': x.get(y, np.nan) for y in range(2013, 2026)}))
    T = pd.DataFrame(tests); T.to_csv(B + 'm5_fx_tests.csv', index=False, float_format='%.10g')

    # ------------------------------------------------------------ the May gap of each season, split into its parts
    may = []
    for uid in SBM.PRIMARY:
        s = BL.LOGP[uid]
        gap, D, W = components(s)
        for y in range(2013, 2026):
            o, cut, o12 = pd.Period(f'{y}-05', 'M'), pd.Period(f'{y}-04', 'M'), pd.Period(f'{y - 1}-05', 'M')
            if o not in gap.index or len(gap.loc[:cut]) < BL.MIN_CONTEXT:
                continue
            row = dict(unique_id=uid, season=y, gap_dev=gap[o] - gap.loc[:cut].mean(), x_dom=D[o] - D.loc[:cut].mean(),
                       x_world=-(W[o] - W.loc[:cut].mean()))
            if o12 in s.index:
                row.update(d_dom_rs=s[o] - s[o12], d_fx=LFX1[o] - LFX1[o12], d_world_usd=LHRW1[o] - LHRW1[o12], d_gap=gap[o] - gap.get(o12, np.nan))
            may.append(row)
    MG = pd.DataFrame(may)
    MG.to_csv(B + 'm5_fx_may_gap.csv', index=False, float_format='%.6f')
    MGm = MG.groupby('season').mean(numeric_only=True)

    # ------------------------------------------------------------ key numbers
    def qsd(a, b):
        x = (SQ[b] - SQ[a]).dropna()                   # positive = model a scores better (lower loss)
        return dict(seasons=len(x), mean=float(x.mean()), p_one_sided=signflip(x), p_other_side=signflip(-x),
                    wins=int((x > 0).sum()), losses=int((x < 0).sum()))
    t2 = T[(T.gamma == 2)].set_index(['tier', 'contrast'])
    Dp = Dg[Dg.unique_id.isin(SBM.PRIMARY)]
    J = {'identity_max_abs': IDENT, 'split_max_abs': float(Dg.split_err.max()),
         'rebuild_check': {'max_abs_vs_m_m5': exact, 'max_log_diff_vs_stored_m5': rebuild_err, 'rows': int(len(chk))},
         'qs_tier': {f'{a}|{b}': float(v) for a, b, v in zip(S.tier, S.model, S.qs)},
         'qs_regime_primary': {f'{a}|{b}': float(v) for a, b, v in zip(SR.model, SR.regime, SR.qs)},
         'qs_season_test_primary': {f'{a} vs {b}': qsd(a, b) for a in VARIANTS for b in ['m5', 'sarima']},
         'decisions_gamma2': {f'{a}|{c}': dict(mean=float(r.mean_diff_pp), p=float(r.p_one_sided), p_other=float(r.p_other_side),
                                               wins=int(r.wins), losses=int(r.losses), d2022=float(r.d2022), d2025=float(r.d2025))
                              for (a, c), r in t2.iterrows()},
         'ce_gamma2_primary': {f'{m}|{f}': float(v) for (m, f), v in
                               Dd[(Dd.tier == 'primary') & (Dd.gamma == 2)].groupby(['model', 'form']).V.apply(lambda v: ce(v, 2)).items()},
         'slopes_primary_median_by_cut': Dp.groupby('cut')[['beta_m5', 'beta_dom', 'beta_world', 'beta_two_dom', 'beta_two_world', 'corr_parts']].median().to_dict('index'),
         'may_gap_primary_mean': {str(y): {k: float(v) for k, v in r.items()} for y, r in MGm.iterrows()}}
    with open(B + 'm5_fx.json', 'w') as fh:
        json.dump(J, fh, indent=1, default=float)

    pd.set_option('display.width', 250)
    print('identity', IDENT, 'rebuild', J['rebuild_check'])
    print(S[S.model.isin(VARIANTS + ['m5', 'sarima'] + [v + '+R' for v in VARIANTS] + ['m5+R', 'sarima+R'])].round(4).to_string(index=False))
    print(SR.pivot(index='model', columns='regime', values='qs').round(4).to_string())
    print(json.dumps(J['qs_season_test_primary'], indent=1))
    print(T[(T.gamma == 2)][['tier', 'contrast', 'seasons', 'mean_diff_pp', 'p_one_sided', 'p_other_side', 'wins', 'losses', 'd2022', 'd2025']].round(3).to_string(index=False))
    print(Dd[(Dd.tier == 'primary') & (Dd.gamma == 2)].groupby(['model', 'form']).V.apply(lambda v: ce(v, 2)).unstack().round(2))
    print(Dp.groupby('cut')[['beta_m5', 'beta_dom', 'beta_world', 'beta_two_dom', 'beta_two_world', 'corr_parts']].median().round(4).to_string())
    print(MGm.round(3).to_string())
