"""
Trade-aware M5 (exploratory, v1.15; listed in Table 6 as not in the plan).

M5 pulls its SARIMA forecast toward the world price: k * beta * (gap - mean gap) at horizon k, where gap is the log domestic
price minus last month's log world price (benchmark_local.m_m5). The pull assumes that the gap closes through trade. The
trade-aware M5 lets the pull act only while the channel that would close the gap is open at the origin (trade_state.py):
  d_o = gap_o - mean gap;  open_o = import channel open if d_o > 0 (domestic price high: pulled down through imports),
                                    export channel open if d_o < 0 (domestic price low: pulled up through exports);
  forecast = SARIMA + k * beta_T * d_o * open_o, then M5's support-price floor;
  beta_T = M5's pooled least-squares slope (no intercept) with the regressor d_t * open_t, so that months in which the
           channel was closed do not inform the slope. With every channel open the model is M5 exactly (checked below).
Everything else is M5: the stored SARIMA forecasts, the floor and its reach, the recalibration (+R), the scored rows and
decision rule B with the base costs. The specification was fixed before any score was computed. It was prompted by the
observation that M5's pull made forecasts worse from October 2025, when wheat imports and exports were banned, so the
backtest is not a clean test of the idea; the 2027 forecasts registered on OSF are.

Diagnostic (not a forecaster): the same rows regressed on d_t * open_t and d_t * (1 - open_t) separately, per series and
cut (beta_open equals beta_T; beta_closed is the slope in months when the channel was closed). The pooled rows overlap
across horizons, so no standard errors are given.

Outputs (results/): m5_trade_forecasts.csv.gz (price levels, as local_forecasts.csv.gz), m5_trade_gate.csv (gap and
channel at each origin), m5_trade_slopes.csv, m5_trade_scores.csv, m5_trade_scores_regime.csv, m5_trade_season_qs.csv,
m5_trade_decisions.csv, m5_trade_tests.csv, m5_trade.json
"""
import itertools
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import score_benchmark as SBM
import trade_state as TS
from decisions_v3 import build_cases, to100, u, u_inv, decide, tier, GAMMAS, COSTS, load as load_dec
from paths import RESULTS

B = RESULTS
QC = SBM.QC; H = BL.H
MODELS = ['m5_trade', 'm5', 'sarima']


def gate(t, d):
    imp, exp_ = TS.state_at(t)
    return imp if d > 0 else exp_


def m5_gated(s, cut, origins, uid, sar, use_gate, diag=None):
    """benchmark_local.m_m5 with the pull switched off while the relevant trade channel is closed (use_gate=True);
    use_gate=False repeats m_m5's arithmetic exactly."""
    tr = s.loc[:cut]
    gap = (s - BL.LW1.reindex(s.index)).dropna()
    rows = []
    for h in range(1, H + 1):
        c = BL.changes(tr, h); c = c[c.index + h <= cut]
        mm = c.groupby(c.index.month).transform('mean')
        ex = ((c - mm) / h)
        g = gap.reindex(c.index)
        rows.append(pd.DataFrame({'ex': ex.values, 'g': g.values, 't': c.index}))
    R = pd.concat(rows).dropna()
    gbar = gap.loc[:cut].mean()
    d = R.g - gbar
    if use_gate:
        op = np.array([gate(t, dv) for t, dv in zip(R.t, d)], float)
        x = d * op
    else:
        op = np.ones(len(R)); x = d
    beta = float((x * R.ex).sum() / (x ** 2).sum())
    if diag is not None:
        cl = d * (1 - op)
        diag.append(dict(unique_id=uid, cut=str(cut), beta=beta, n_rows=len(R), n_open=int(op.sum()),
                         beta_closed=float((cl * R.ex).sum() / (cl ** 2).sum()) if (op == 0).any() else np.nan))
    grain = not uid.startswith('fao_flour')
    if grain:
        rat = []
        for o in tr.index:
            F, q = BL.floor_state(o)
            if q == 1.0 and not np.isnan(F):
                rat.append(np.exp(tr[o]) / F)
        f = np.percentile(rat, 5) if len(rat) > 12 else 0.95
    out, gates = {}, {}
    for o in origins:
        Q = sar[o].copy()
        do = gap.get(o, gbar) - gbar
        if use_gate:
            go = gate(o, do)
            Q = Q + (np.arange(1, H + 1) * beta * do * go)[:, None]
            gates[o] = (do, 'import' if do > 0 else 'export', go)
        else:
            Q = Q + (np.arange(1, H + 1) * beta * do)[:, None]
        if grain:
            new = []
            for i in range(H):
                F, q = BL.floor_for(o, o + i + 1)
                new.append(BL._mix_floor(Q[i], np.log(f * F) - s[o], q) if (q > 0 and not np.isnan(F)) else Q[i])
            Q = np.vstack(new)
        out[o] = Q
    return out, gates


def ce(v, g):
    return 100 * (u_inv(u(np.asarray(v), g).mean(), g) - 1)


def signflip(x):
    x = np.asarray(x); sg = np.array(list(itertools.product([-1.0, 1.0], repeat=len(x))))
    return float(((sg * x).mean(1) >= x.mean() - 1e-12).mean())


if __name__ == '__main__':
    # ------------------------------------------------------------ forecasts: M5 rebuilt (check) and the trade-aware M5
    LF = pd.read_csv(B + 'local_forecasts.csv.gz')
    LF = LF[LF.model.isin(['sarima', 'm5'])].copy()
    LF['o'] = pd.PeriodIndex(LF.origin, freq='M')
    rows, grows, diag = [], [], []
    exact = 0.0
    for uid, g in LF[LF.model == 'sarima'].groupby('unique_id'):
        s = BL.LOGP[uid]
        g = g.sort_values(['o', 'h'])
        for cut, gc in g.groupby(g.o.map(lambda p: pd.Period(f'{BL.season_of(p)}-04', 'M'))):
            sar = {o: np.log(go[QC].to_numpy(float)) - s[o] for o, go in gc.groupby('o') if len(go) == H}
            orgs = sorted(sar)
            ref = BL.m_m5(s, cut, orgs, uid, sar, use_gap=True, use_floor=True)
            dm, dg = [], []
            full, _ = m5_gated(s, cut, orgs, uid, sar, use_gate=False, diag=dm)
            exact = max(exact, max(float(np.abs(full[o] - ref[o]).max()) for o in orgs))
            trd, gates = m5_gated(s, cut, orgs, uid, sar, use_gate=True, diag=dg)
            dg[0]['beta_m5'] = dm[0]['beta']; diag += dg
            for name, res in [('m5_full', full), ('m5_trade', trd)]:
                for o, Q in res.items():
                    lvl = np.exp(s[o] + np.sort(Q, axis=1))
                    for h in range(H):
                        rows.append((name, uid, str(o), h + 1, *lvl[h]))
            for o, (do, ch, go) in gates.items():
                grows.append((uid, str(o), do, ch, int(go)))
    assert exact < 1e-12, exact                       # with every channel open the code is M5's, digit for digit
    V = pd.DataFrame(rows, columns=['model', 'unique_id', 'origin', 'h'] + QC)
    chk = V[V.model == 'm5_full'].merge(LF[LF.model == 'm5'][['unique_id', 'origin', 'h'] + QC], on=['unique_id', 'origin', 'h'], suffixes=('', '_st'))
    rebuild_err = float(np.abs(np.log(chk[QC].to_numpy(float) / chk[[c + '_st' for c in QC]].to_numpy(float))).max())
    assert rebuild_err < 1e-5 and len(chk) == (LF.model == 'm5').sum(), rebuild_err
    V = V[V.model == 'm5_trade']
    V.to_csv(B + 'm5_trade_forecasts.csv.gz', index=False, compression='gzip', float_format='%.6g')
    G = pd.DataFrame(grows, columns=['unique_id', 'origin', 'd', 'channel', 'open'])
    G.to_csv(B + 'm5_trade_gate.csv', index=False, float_format='%.6f')
    D = pd.DataFrame(diag)
    D.to_csv(B + 'm5_trade_slopes.csv', index=False, float_format='%.6g')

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
    gk = G.assign(o=pd.PeriodIndex(G.origin, freq='M'))[['unique_id', 'o', 'open', 'channel']]
    F = F.merge(gk, on=['unique_id', 'o'], how='left')
    S = F[F.season <= 2025].groupby(['tier', 'model']).agg(qs=('qs', 'mean'), cov80=('cov80', 'mean'), n=('qs', 'size')).reset_index()
    S.to_csv(B + 'm5_trade_scores.csv', index=False, float_format='%.10g')
    SR = F[F.tier == 'primary'].groupby(['model', 'regime']).agg(qs=('qs', 'mean'), cov80=('cov80', 'mean'), n=('qs', 'size')).reset_index()
    SR.to_csv(B + 'm5_trade_scores_regime.csv', index=False, float_format='%.10g')
    # season-level quantile scores (primary, seasons 2013-2025) and rows where the gate is closed
    SQ = F[(F.tier == 'primary') & (F.season <= 2025)].groupby(['model', 'season']).qs.mean().unstack(0)
    SQ.to_csv(B + 'm5_trade_season_qs.csv', float_format='%.10g')
    prim = F[(F.tier == 'primary') & (F.season <= 2025) & (F.model == 'm5_trade')]
    closed_share = prim.groupby('regime').open.apply(lambda v: float((v == 0).mean()))
    closed_by_channel = prim[prim.open == 0].groupby('channel').size()
    pg = F[(F.tier == 'primary') & (F.season <= 2025) & F.model.isin(['m5_trade', 'm5', 'sarima'])].copy()
    pg['gate'] = np.where(pg.open == 1, 'open', 'closed')
    qs_gate = pg.groupby(['regime', 'gate', 'model']).agg(qs=('qs', 'mean'), n=('qs', 'size')).reset_index()

    # ------------------------------------------------------------ decisions (rule B, base costs), as in ablation_m5_v3.py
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
    Dd.to_csv(B + 'm5_trade_decisions.csv', index=False, float_format='%.8f')

    tests = []
    for trr in ['primary', 'validation', 'robustness']:
        for gm in [2, 0, 4]:
            d = Dd[(Dd.tier == trr) & (Dd.gamma == gm) & (Dd.form == 'prob')]
            sc = {m: d[d.model == m].groupby('season').V.apply(lambda v: ce(v, gm)) for m in d.model.unique()}
            for a, b in [('m5_trade', 'm5'), ('m5_trade+R', 'm5+R'), ('m5_trade', 'sarima'), ('m5_trade+R', 'sarima+R'),
                         ('m5', 'sarima'), ('m5+R', 'sarima+R')]:
                x = (sc[a] - sc[b]).dropna()
                tests.append(dict(tier=trr, gamma=gm, contrast=f'{a} - {b}', seasons=len(x), mean_diff_pp=x.mean(), p_one_sided=signflip(x),
                                  p_other_side=signflip(-x), wins=int((x > 1e-9).sum()), losses=int((x < -1e-9).sum()),
                                  **{f'd{y}': x.get(y, np.nan) for y in range(2013, 2026)}))
    T = pd.DataFrame(tests); T.to_csv(B + 'm5_trade_tests.csv', index=False, float_format='%.10g')

    # ------------------------------------------------------------ key numbers
    def qsd(a, b):
        x = (SQ[b] - SQ[a]).dropna()                   # positive = model a scores better (lower loss)
        return dict(seasons=len(x), mean=float(x.mean()), p_one_sided=signflip(x), p_other_side=signflip(-x),
                    wins=int((x > 0).sum()), losses=int((x < 0).sum()))
    t2 = T[(T.gamma == 2)].set_index(['tier', 'contrast'])
    Dp = D[D.unique_id.isin(SBM.PRIMARY)]
    TL = TS.timeline()
    J = {'timeline_rows': int(len(TL)), 'timeline_first_year': int(TL.pm.min().year), 'timeline_last_year': int(TL.pm.max().year),
         'rebuild_check': {'max_abs_vs_m_m5': exact, 'max_log_diff_vs_stored_m5': rebuild_err, 'rows': int(len(chk))},
         'qs_tier': {f'{a}|{b}': float(v) for a, b, v in zip(S.tier, S.model, S.qs)},
         'qs_regime_primary': {f'{a}|{b}': float(v) for a, b, v in zip(SR.model, SR.regime, SR.qs)},
         'qs_season_test_primary': {'m5_trade vs m5': qsd('m5_trade', 'm5'), 'm5_trade+R vs m5+R': qsd('m5_trade+R', 'm5+R'),
                                    'm5_trade vs sarima': qsd('m5_trade', 'sarima'), 'm5_trade+R vs sarima+R': qsd('m5_trade+R', 'sarima+R')},
         'closed_share_primary_by_regime': closed_share.to_dict(),
         'closed_rows_primary_by_channel': {k: int(v) for k, v in closed_by_channel.items()},
         'qs_by_gate_primary': {f'{r.regime}|{r.gate}|{r.model}': dict(qs=float(r.qs), n=int(r.n)) for r in qs_gate.itertuples()},
         'decisions_gamma2': {f'{a}|{c}': dict(mean=float(r.mean_diff_pp), p=float(r.p_one_sided), p_other=float(r.p_other_side),
                                               wins=int(r.wins), losses=int(r.losses), d2022=float(r.d2022), d2025=float(r.d2025))
                              for (a, c), r in t2.iterrows()},
         'ce_gamma2_primary': {f'{m}|{f}': float(v) for (m, f), v in
                               Dd[(Dd.tier == 'primary') & (Dd.gamma == 2)].groupby(['model', 'form']).V.apply(lambda v: ce(v, 2)).items()},
         'slopes_primary_last_cut': Dp[Dp.cut == Dp.cut.max()][['unique_id', 'beta_m5', 'beta', 'beta_closed', 'n_rows', 'n_open']].to_dict('records'),
         'slopes_primary_median_by_cut': Dp.groupby('cut')[['beta_m5', 'beta', 'beta_closed']].median().to_dict('index')}
    with open(B + 'm5_trade.json', 'w') as fh:
        json.dump(J, fh, indent=1, default=float)

    pd.set_option('display.width', 250)
    print('rebuild', J['rebuild_check'])
    print(S[S.model.isin(['m5_trade', 'm5', 'sarima', 'm5_trade+R', 'm5+R', 'sarima+R'])].round(4).to_string(index=False))
    print(SR.pivot(index='model', columns='regime', values='qs').round(4).to_string())
    print(json.dumps(J['qs_season_test_primary'], indent=1))
    print('closed share', closed_share.round(3).to_dict(), dict(closed_by_channel))
    print(qs_gate.pivot_table(index=['regime', 'gate'], columns='model', values='qs').round(4).to_string())
    print(T[T.gamma == 2][['tier', 'contrast', 'seasons', 'mean_diff_pp', 'p_one_sided', 'p_other_side', 'wins', 'losses', 'd2022', 'd2025']].round(3).to_string(index=False))
    print(Dd[(Dd.tier == 'primary') & (Dd.gamma == 2)].groupby(['model', 'form']).V.apply(lambda v: ce(v, 2)).unstack().round(2))
    print(Dp.groupby('cut')[['beta_m5', 'beta', 'beta_closed', 'n_open', 'n_rows']].median().round(4).to_string())
