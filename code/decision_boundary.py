"""
When can the full forecast distribution change a sell-or-wait decision? (exploratory, v1.15)

Rule B (decisions_v3.decide) compares, each month km, the value of selling now with the best future option j. With a single
number the option is worth M_j = V_j(median); with the full distribution it is worth its certainty equivalent C_j. Point advice
waits if max M_j > V_now, probabilistic advice if max C_j > V_now. So, with
    delta = ln(max M / V_now)          the median gain from waiting, net of costs
    wedge = ln(max M) - ln(max C)      what the shape of the forecast does to the best option,
the two kinds of advice differ in month km exactly when delta lies between 0 and wedge: 0 < delta <= wedge (point advice
waits, probabilistic advice sells) or wedge < delta <= 0 (point advice sells, probabilistic advice waits); both sell on a tie. For a forecast log price Y,
    ln M_j - ln C_j  ~  (median(Y) - mean(Y)) + (gamma - 1) var(Y) / 2,
a skew part and a spread part (exact for a lognormal with no storage cost). Two consequences checked here: for log-symmetric
forecasts (SARIMA, ETS) the two kinds of advice agree at gamma = 1; and in a month where they differ, the forecast itself values
the gain from following the distribution (the 'ex ante' value) at less than the wedge on the best option (the 'bound').

Walks the same cases as decisions_v3.py (primary panel, seasons 2013-2025, base costs, rule B, the paper's 24 forecasters,
gamma 0, 1, 2, 4) along the months both kinds of advice still hold grain, and stops at the first month where they differ.
Outputs: results/decision_boundary_points.csv.gz (one row per decision month), results/decision_boundary_seasons.csv.gz
(one row per forecaster x market x season x gamma), results/decision_boundary.json (summaries for the paper).
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
from paths import RESULTS

B = RESULTS
BASE = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
F24 = BASE + [m + '+R' for m in BASE]
SYM = ['sarima', 'sarima+R', 'ets', 'ets+R']           # Gaussian in log price: median = mean
GAMMAS = [0, 1, 2, 4]


def regime(s):
    return 'R1' if s <= 2023 else str(s)


def walk(R, DIST, g, r, lam):
    """Months while both kinds of advice hold grain, up to and including the first month where they differ."""
    pts = []
    for km in range(8):
        now = DV.value(R[km], km, r, lam); H = 8 - km
        Vm = np.array([DV.value(R[km] * DIST['point'][km][h - 1, 0], km + h, r, lam) for h in range(1, H + 1)])
        UV = np.array([DV.u(DV.value(R[km] * DIST['prob'][km][h - 1], km + h, r, lam), g).mean() for h in range(1, H + 1)])
        Vc = DV.u_inv(UV, g)
        un = DV.u(np.array([now]), g).mean()
        p_sell = bool(un >= DV.u(Vm, g).max()); q_sell = bool(un >= UV.max())     # the comparisons decide() makes
        jm, jc = int(np.argmax(Vm)), int(np.argmax(Vc))
        rec = dict(km=km, now=now, maxM=Vm.max(), maxC=Vc.max(), delta=np.log(Vm.max() / now),
                   wedge=np.log(Vm.max()) - np.log(Vc.max()), h_best_point=jm + 1, h_best_prob=jc + 1,
                   point_sells=p_sell, prob_sells=q_sell, disagree=p_sell != q_sell, exante=0.0, bound=0.0)
        if q_sell and not p_sell:          # point waits, probabilistic sells: forecast-implied gain now - C(best point option)
            rec.update(exante=now - Vc[jm], bound=Vm[jm] - Vc[jm])
        elif p_sell and not q_sell:        # point sells, probabilistic waits (low risk aversion or right skew)
            rec.update(exante=Vc[jc] - now, bound=Vc[jc] - Vm[jc])
        pts.append(rec)
        if p_sell or q_sell:
            break
    return pts


def shape_terms(F_km, h):
    """Skew part (median - mean of the log ratio) and spread part var/2, from the 100 levels the rule uses."""
    Y = DV.to100(F_km)[h - 1]
    return F_km[h - 1, 9] - Y.mean(), Y.var() / 2


if __name__ == '__main__':
    D, price, pol = DV.load()
    D = D[D.unique_id.isin(DV.PRIMARY) & D.model.isin(F24)].copy()
    cases = DV.build_cases(D, price)
    spread, lam = DV.COSTS['base']
    P, S, T = [], [], []
    for (m, uid, s), (R, F) in sorted(cases.items()):
        if not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        DIST = {'point': {km: np.exp(F[km][:, 9:10]) for km in F}, 'prob': {km: np.exp(DV.to100(F[km])) for km in F}}
        for h in [3, 6, 8]:
            sk, hv = shape_terms(F[0], h)
            T.append(dict(model=m, unique_id=uid, season=s, h=h, skew_part=sk, spread_part=hv))
        for g in GAMMAS:
            Vpt, kpt = DV.decide(R, DIST, g, r, lam, 'point', 'B')
            Vpr, kpr = DV.decide(R, DIST, g, r, lam, 'prob', 'B')
            pts = walk(R, DIST, g, r, lam)
            for p in pts:
                P.append(dict(model=m, unique_id=uid, season=s, gamma=g, **p))
            last = pts[-1]
            if last['disagree'] != (kpt != kpr):
                raise RuntimeError(f'walk and decide() disagree for {m} {uid} {s} gamma {g}')
            S.append(dict(model=m, unique_id=uid, season=s, gamma=g, k_point=kpt, k_prob=kpr, V_point=Vpt, V_prob=Vpr,
                          gap=Vpr - Vpt, differ=kpt != kpr, first_km=last['km'] if last['disagree'] else np.nan,
                          exante=last['exante'], bound=last['bound']))
    P, S, T = pd.DataFrame(P), pd.DataFrame(S), pd.DataFrame(T)
    # the identity behind Figure 9: the two kinds of advice differ exactly when delta lies between 0 and the wedge
    lo, hi = np.minimum(0, P.wedge), np.maximum(0, P.wedge)
    inside = (P.delta >= lo - 1e-9) & (P.delta <= hi + 1e-9) & (P.wedge.abs() > 1e-12)
    if (P.disagree & ~inside).any() or (~P.disagree & inside & (P.delta.abs() > 1e-9) & ((P.delta - P.wedge).abs() > 1e-9)).any():
        raise RuntimeError('a decision month breaks the band identity')
    for X in (P, S, T):
        X['regime'] = X.season.map(regime)
    P.to_csv(B + 'decision_boundary_points.csv.gz', index=False, compression='gzip', float_format='%.8g')
    S.to_csv(B + 'decision_boundary_seasons.csv.gz', index=False, compression='gzip', float_format='%.8g')

    pct = lambda x: 100 * float(np.mean(x))
    def block(d):
        return dict(n=int(len(d)), same_month_pct=pct(~d.differ), exante_pp=pct(d.exante), bound_pp=pct(d.bound),
                    realized_pp=pct(d.gap), exante_when_differ_pp=pct(d.exante[d.differ]) if d.differ.any() else None)
    out = {'by_gamma_regime': {f'{g}|{rg}': block(d) for (g, rg), d in S.groupby(['gamma', 'regime'])},
           'by_gamma_all': {str(g): block(d) for g, d in S.groupby('gamma')},
           'by_model_gamma': {f'{m}|{g}': block(d) for (m, g), d in S.groupby(['model', 'gamma'])},
           'by_model_gamma_R1': {f'{m}|{g}': block(d) for (m, g), d in S[S.regime == 'R1'].groupby(['model', 'gamma'])}}
    sy = S[S.model.isin(SYM)]
    out['symmetric_models'] = SYM
    out['symmetric_same_month_by_gamma'] = {str(g): pct(~d.differ) for g, d in sy.groupby('gamma')}
    out['symmetric_same_month_gamma1_by_regime'] = {rg: pct(~d.differ) for rg, d in sy[sy.gamma == 1].groupby('regime')}
    # shape of the forecasts at the May origin, six months ahead (seasons 2013-2023), medians over market-seasons
    t6 = T[(T.h == 6) & (T.regime == 'R1')].groupby('model')[['skew_part', 'spread_part']].median()
    out['shape_h6_R1_median_pct'] = {m: {'skew': 100 * float(a), 'spread': 100 * float(b)} for m, (a, b) in t6.iterrows()}
    tw = T[T.h == 6].groupby('regime')[['spread_part']].median()
    out['spread_h6_by_regime_median_pct'] = {rg: 100 * float(v) for rg, v in tw.spread_part.items()}
    # the wedge formula against the exact wedge (gamma 2), at every decision month and the longest horizon
    chk = []
    for (m, uid, s), (R, F) in sorted(cases.items()):
        if not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        for km in range(8):
            h = 8 - km; Y = DV.to100(F[km])[h - 1]; med = F[km][h - 1, 9]
            V = DV.value(R[km] * np.exp(Y), km + h, r, lam); Mv = DV.value(R[km] * np.exp(med), km + h, r, lam)
            for g in [0, 2, 4]:
                C = DV.u_inv(DV.u(V, g).mean(), g)
                chk.append((g, np.log(Mv) - np.log(C), (med - Y.mean()) + (g - 1) * Y.var() / 2))
    K = pd.DataFrame(chk, columns=['g', 'exact', 'formula'])
    out['wedge_formula_check'] = {str(g): dict(corr=float(np.corrcoef(d.exact, d.formula)[0, 1]),
                                                median_abs_diff_pp=100 * float((d.exact - d.formula).abs().median()),
                                                median_exact_pp=100 * float(d.exact.median()), n=int(len(d)))
                                  for g, d in K.groupby('g')}
    # decision months: how often the median gain from waiting falls inside the wedge, and how wide the wedge is
    P2 = P[P.gamma == 2]
    out['points_gamma2'] = {rg: dict(n=int(len(d)), share_in_band_pct=pct(d.disagree), median_wedge_pp=100 * float(d.wedge.median()),
                                     median_abs_delta_pp=100 * float(d.delta.abs().median()))
                            for rg, d in P2.groupby('regime')}
    out['n_cases'] = int(S.groupby('gamma').size().iloc[0])
    # v1.21: the direction of each difference at gamma 2 (an outside review of v1.20 showed that the text named only one).
    # 'earlier': point advice waits and probabilistic advice sells now; 'later': point advice sells and probabilistic advice waits
    def dirs(d):
        d = d[d.disagree]
        return dict(n=int(len(d)), earlier=int((~d.point_sells & d.prob_sells).sum()), later=int((d.point_sells & ~d.prob_sells).sum()))
    out['direction_gamma2'] = {'all': dirs(P2), 'ens+R': dirs(P2[P2.model == 'ens+R']),
                               'all_by_regime': {rg: dirs(d) for rg, d in P2.groupby('regime')},
                               'n_negative_wedge': int((P2.wedge < 0).sum()), 'n_months': int(len(P2))}
    json.dump(out, open(B + 'decision_boundary.json', 'w'), indent=1)
    e = out['by_model_gamma']['ens+R|2']; a = out['by_gamma_all']['2']
    print('market-seasons per gamma:', out['n_cases'], '| symmetric models, same month at gamma 1:', out['symmetric_same_month_by_gamma']['1'])
    print(f"ens+R gamma 2: same month {e['same_month_pct']:.1f}%, ex ante {e['exante_pp']:.2f}, bound {e['bound_pp']:.2f}, realized {e['realized_pp']:.2f}")
    print(f"24 forecasters gamma 2: same month {a['same_month_pct']:.1f}%, ex ante {a['exante_pp']:.2f}, bound {a['bound_pp']:.2f}, realized {a['realized_pp']:.2f}")
