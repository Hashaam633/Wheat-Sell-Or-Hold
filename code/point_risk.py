"""
Exploratory (added in v1.18, after an outside review of v1.17): the median forecast plus a spread from its own past errors
("point plus historical risk").

Question: does a forecaster's own predictive distribution add anything to its median beyond the typical size and shape of its
past errors? For each base model m (the 11 trained models and the ensemble), each primary-panel market, decision origin o and
horizon h, the new distribution keeps m's median and takes its spread from m's past errors at the same horizon:
  errors   e = y - median (log price ratio), from all of m's forecasts on the five primary markets (pooled) with origins from
           January 2010 (the warm-up seasons included) whose target month o' + h was observed by o (target <= o: the price of
           month t is known at the end of month t, as in the recalibration of score_benchmark.py); masked (imputed) months excluded
  shape    the empirical quantiles of e - median(e) at the 19 levels 0.05 ... 0.95 (numpy's default interpolation), so the
           median of the new distribution equals m's median and the point advice is unchanged
  window   main: all past errors (expanding); check: errors from origins in the 36 months before o
  minimum  30 errors; every decision row has more (checked)
The new forecasts are used exactly like the others (decisions_v3.py: to100 interpolation and linear tails; rule B with
gamma 0, 1, 2, 4 at base costs; safety_first.py: rule SF, main setting). Recalibration does not change a median, so the new
forecast is the same for m and m+R. Comparisons on the primary panel, seasons 2013-2025, season-level differences and the
exact one-sided sign-flip test:
  PR - point          the median plus past-error spread against the median alone (what typical risk adds)
  native - PR         the model's own distribution (as issued, and recalibrated: +R) against the median plus past-error spread
Checks: decisions with the native forecasts reproduce decisions_v3_rows.csv.gz and safety_first_rows.csv.gz; the new medians
equal the old ones; no error with a target after its origin is used.
Output: results/point_risk.json, results/point_risk_rows.csv.gz
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import safety_first as SFm
import score_benchmark as SB
from paths import COMPILED, RESULTS

BASE = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
MIN_ERR = 30
WINDOWS = {'pr': None, 'pr36': 36}


def past_errors():
    F = SB.add_ensemble(SB.load())
    F = F[(F.o >= pd.Period('2010-01', 'M')) & F.model.isin(BASE) & F.unique_id.isin(DV.PRIMARY) & ~F.masked & F.y.notna()].copy()
    F['e'] = F.y - F['q0.50']
    F['t'] = [o + int(h) for o, h in zip(F.o, F.h)]
    return F[['model', 'unique_id', 'o', 'h', 't', 'e']]


def pr_quantiles(E, D):
    """Replace the quantiles of the decision rows D (one base model) with median + centred past-error quantiles."""
    out = {}
    for w, months in WINDOWS.items():
        Q = D[DV.QC].to_numpy().copy(); n_used = np.zeros(len(D), int); max_t = []
        for (h, o), idx in D.groupby(['h', 'o']).indices.items():
            e = E[(E.h == h) & (E.t <= o)]
            if months is not None:
                e = e[e.o > o - months]
            n_used[idx] = len(e)
            if len(e):
                max_t.append((e.t.max(), o))
            if len(e) < MIN_ERR:
                continue
            x = e.e.to_numpy(); x = x - np.median(x)
            Q[idx] = D['q0.50'].to_numpy()[idx][:, None] + np.quantile(x, DV.QL)[None, :]
        assert n_used.min() >= MIN_ERR, (w, n_used.min())
        assert all(t <= o for t, o in max_t)                              # no error from after the origin
        out[w] = (Q, int(n_used.min()), int(np.median(n_used)))
    return out


if __name__ == '__main__':
    E = past_errors()
    D, price, pol = DV.load()
    D = D[D.unique_id.isin(DV.PRIMARY)]
    native = D[D.model.isin(BASE + [m + '+R' for m in BASE])]
    new, nerr = [], {}
    for m in BASE:
        Dm = D[D.model == m].reset_index(drop=True)
        res = pr_quantiles(E[E.model == m], Dm)
        for w, (Q, nmin, nmed) in res.items():
            Dn = Dm.copy(); Dn[DV.QC] = Q; Dn['model'] = f'{m}~{w}'
            assert np.allclose(Dn['q0.50'], Dm['q0.50'], atol=1e-12)        # the median, hence point advice, is unchanged
            new.append(Dn); nerr[f'{m}~{w}'] = {'min': nmin, 'median': nmed}
    DD = pd.concat([native] + new, ignore_index=True)
    cases = DV.build_cases(DD, price)

    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv'); cost = dict(zip(C.season, C.cost_market_with_rent_rs40kg))
    spread, lam = DV.COSTS['base']
    S = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz')
    S = S[(S.costs == 'base') & (S.rule == 'B') & (S.kbar == 8)].set_index(['model', 'form', 'gamma', 'unique_id', 'season'])
    SF0 = pd.read_csv(RESULTS + 'safety_first_rows.csv.gz')
    SF0 = SF0[SF0.setting == 'main'].set_index(['model', 'form', 'unique_id', 'season'])
    rows, worst, worst_sf = [], 0.0, 0.0
    for (m, uid, s), (R, F) in cases.items():
        if not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        b = cost[s] / price[(uid, pd.Period(f'{s}-05', 'M'))]
        DIST = {'point': {km: np.exp(F[km][:, 9:10]) for km in F}, 'prob': {km: np.exp(DV.to100(F[km])) for km in F}}
        forms = ['prob'] if '~' in m else ['point', 'prob']
        for form in forms:
            for g in DV.GAMMAS:
                V, k = DV.decide(R, DIST, g, r, lam, form, 'B', 8)
                if '~' not in m:
                    st = S.loc[(m, form, g, uid, s)]; worst = max(worst, abs(V - st.V) + abs(k - st.k))
                rows.append((m, form, 'B', g, uid, s, V, k, np.nan))
            V, k = SFm.decide_sf(R, DIST, r, lam, form, b, 0.10, 'roy')
            if '~' not in m and m in SFm.FORECASTERS:
                st = SF0.loc[(m, form, uid, s)]; worst_sf = max(worst_sf, abs(V - st.V) + abs(k - st.k))
            rows.append((m, form, 'SF', np.nan, uid, s, V, k, b))
    assert worst < 1e-7 and worst_sf < 1e-7, (worst, worst_sf)
    X = pd.DataFrame(rows, columns=['model', 'form', 'rule', 'gamma', 'unique_id', 'season', 'V', 'k', 'b'])
    X.to_csv(RESULTS + 'point_risk_rows.csv.gz', index=False, compression='gzip', float_format='%.8f')

    def season_ce(d, g):
        return d.groupby('season').V.apply(lambda v: DV.u_inv(DV.u(v.to_numpy(), g).mean(), g) - 1)

    def get(m, form, rule='B', g=2):
        d = X[(X.model == m) & (X.form == form) & (X.rule == rule)]
        return d[d.gamma == g] if rule == 'B' else d

    def contrast(a, b, g=2):
        x = 100 * (season_ce(a, g) - season_ce(b, g)); return x

    def sf_short(d):
        return d.assign(sh=(d.V < d.b - 1e-12).astype(float)).groupby('season').sh.mean()

    J = {'errors_per_row': nerr, 'rule_B': {}, 'rule_SF': {}}
    for w in WINDOWS:
        for g in DV.GAMMAS:
            res = {}
            for m in BASE:
                pr = get(f'{m}~{w}', 'prob', g=g); pt = get(m, 'point', g=g)
                x1 = contrast(pr, pt, g); x2 = contrast(get(m, 'prob', g=g), pr, g); x3 = contrast(get(m + '+R', 'prob', g=g), pr, g)
                res[m] = {'pr_minus_point': float(x1.mean()), 'p_pr_minus_point': DV.signflip_p(x1),
                          'native_minus_pr': float(x2.mean()), 'p_native_minus_pr': DV.signflip_p(x2),
                          'nativeR_minus_pr': float(x3.mean()), 'p_nativeR_minus_pr': DV.signflip_p(x3),
                          'nonzero_pr_minus_point': int((x1.abs() > 1e-9).sum()),
                          'same_month_pr_point': float((pr.set_index(['unique_id', 'season']).k == pt.set_index(['unique_id', 'season']).k).mean())}
            J['rule_B'][f'{w} gamma {g}'] = res
        res = {}
        for m in BASE:
            pr = get(f'{m}~{w}', 'prob', 'SF'); pt = get(m, 'point', 'SF'); nr = get(m + '+R', 'prob', 'SF'); na = get(m, 'prob', 'SF')
            f1 = sf_short(pt) - sf_short(pr); f2 = sf_short(pr) - sf_short(nr)
            res[m] = {'short_point_pct': 100 * float((pt.V < pt.b - 1e-12).mean()), 'short_pr_pct': 100 * float((pr.V < pr.b - 1e-12).mean()),
                      'short_native_pct': 100 * float((na.V < na.b - 1e-12).mean()), 'short_nativeR_pct': 100 * float((nr.V < nr.b - 1e-12).mean()),
                      'pr_fewer_than_point_pp': 100 * float(f1.mean()), 'p_pr_fewer': DV.signflip_p(f1), 'p_pr_more': DV.signflip_p(-f1),
                      'nativeR_fewer_than_pr_pp': 100 * float(f2.mean()), 'p_nativeR_fewer': DV.signflip_p(f2), 'p_nativeR_more': DV.signflip_p(-f2),
                      'mean_V_pr_minus_point_pp': 100 * float(pr.V.mean() - pt.V.mean())}
            J['rule_SF'][w] = res
    # summaries over the 12 base models (rule B, gamma 2; rule SF)
    for w in WINDOWS:
        rb = J['rule_B'][f'{w} gamma 2']
        J[f'summary_{w}'] = {
            'B_pr_better_than_point': sum(v['pr_minus_point'] > 1e-9 for v in rb.values()),
            'B_pr_worse_than_point': sum(v['pr_minus_point'] < -1e-9 for v in rb.values()),
            'B_nativeR_better_than_pr': sum(v['nativeR_minus_pr'] > 1e-9 for v in rb.values()),
            'B_nativeR_worse_than_pr': sum(v['nativeR_minus_pr'] < -1e-9 for v in rb.values()),
            'B_native_better_than_pr': sum(v['native_minus_pr'] > 1e-9 for v in rb.values()),
            'B_native_worse_than_pr': sum(v['native_minus_pr'] < -1e-9 for v in rb.values()),
            'B_any_p_lt_05': sum(min(v['p_pr_minus_point'], v['p_nativeR_minus_pr'], v['p_native_minus_pr']) < 0.05 for v in rb.values()),
            'SF_pr_fewer_than_point': sum(v['pr_fewer_than_point_pp'] > 1e-9 for v in J['rule_SF'][w].values()),
            'SF_pr_more_than_point': sum(v['pr_fewer_than_point_pp'] < -1e-9 for v in J['rule_SF'][w].values()),
            'SF_nativeR_fewer_than_pr': sum(v['nativeR_fewer_than_pr_pp'] > 1e-9 for v in J['rule_SF'][w].values()),
            'SF_nativeR_more_than_pr': sum(v['nativeR_fewer_than_pr_pp'] < -1e-9 for v in J['rule_SF'][w].values())}
    json.dump(J, open(RESULTS + 'point_risk.json', 'w'), indent=1, default=float)
    pd.set_option('display.width', 250)
    for w in WINDOWS:
        print(f'\n=== window {w}: rule B, gamma 2'); print(pd.DataFrame(J['rule_B'][f'{w} gamma 2']).T.round(3).to_string())
        print(f'=== window {w}: rule SF (main)'); print(pd.DataFrame(J['rule_SF'][w]).T.round(3).to_string())
        print(J[f'summary_{w}'])
    print('errors per decision row:', {k: v for k, v in nerr.items() if k.startswith(('ens', 'm5', 'sarima'))})
