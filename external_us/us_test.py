"""
Step 3 of the U.S. test: from forecasts to advice, realized sales and the registered comparisons.

Every step is the paper's code with U.S. data in place of the Pakistani panel:
  ensemble        equal-weight average of the quantiles of the seven models (as in score_benchmark.add_ensemble)
  recalibration   score_benchmark.recalibrate (rate 0.1, 80 percent intervals, one factor per state and crop)
  past errors     point_risk.pr_quantiles (the median plus centered past errors, pooled over the states of the crop; 'pr' uses all
                  past errors, 'pr36' those from origins in the previous 36 months)
  decisions       decisions_v3.decide (rule B), safety_first_log.decide_sf_log (rule SF), execution_lag.decide_lag (one-month lag)
A state's months are relabeled so that its harvest-end month is called May; the nine sale months are then May to January.

Ways of giving advice from the same ensemble, as in Table 4 of the paper:
  median   the median treated as certain            mean    the mean of the recalibrated distribution treated as certain
  pr       median + all past errors                 pr36    median + errors of the last 36 months ("recent errors")
  raw      the ensemble's distribution as issued    recal   the recalibrated distribution ("the model distribution")
  mark36   one number per waiting time: the median price times 1 / mean(1 / exp(e)) over the recent errors e (gamma 2)
  pr24, pr48, pr60   as pr36 with errors of the last 24, 48 and 60 months (rule B, base settings only)

Registered comparisons. Each harvest year 1984-2025 gives one number: the difference between two ways, averaged over the states of
each crop and then over the three crops, in percentage points of the harvest-month price. Two one-sided tests at 5 percent must
agree, or the statement is not made: the sign-flip test of whole harvest years used in the paper and a studentized bootstrap over
harvest years, which allows for skewed differences (paired_tests.py). The readings use the combined 90 percent interval: from the
smaller of the two lower ends to the larger of the two upper ends, unrounded (Section 6 of PROTOCOL.md, seven separate cases).
  PRIMARY    d = pr36 - recal: mean realized net value under rule B, gamma 2, base costs.
             Step 1, not worse by more than the margin: H0 mean(d) <= -1 point.
             Step 2, only if step 1 rejects: (a) better: H0 mean(d) <= 0; (b) equivalent: H0 mean(d) >= +1 point.
             The other direction: the model distribution earns more: H0 mean(d) >= 0.
  SECONDARY  (Holm-adjusted together)  S1 recal - median equivalent within 1 point; S2 pr36 - pr above zero; S3 rule SF, share of
             sales below the reference price, median minus recal above zero; S4 the same when every way uses one common fallback.
Everything else, each crop alone included, is descriptive and is reported whatever it shows.
Output: <results>/us_rows.csv.gz, us_points.csv.gz, us_results.json and a printed summary
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from us_config import (CREDIT_SPREAD, CROPS, FIRST, GAMMAS, GAMMA_MAIN, HERE, MARGIN, MODELS, SCREEN_CATCH, SCREEN_TRAIN, SEASONS, SF_ALPHA, SF_YEARS)
import decisions_v3 as DV
import execution_lag as EL
import paired_tests as PT
import point_risk as PR
import safety_first_log as SL
import score_benchmark as SB

QC, QL = DV.QC, DV.QL
WAYS = ['median', 'mean', 'pr', 'pr36', 'raw', 'recal', 'mark36']
OTHER = {'pr24': 24, 'pr48': 48, 'pr60': 60}                              # window sensitivity
PR.WINDOWS = {'pr': None, 'pr36': 36}                                   # as in the paper
LAM = DV.COSTS['base'][1]
BASE_STORE = DV.C_STORE
MAIN = {'pr36 - recal': ('pr36', 'recal'), 'recal - median': ('recal', 'median'), 'pr36 - median': ('pr36', 'median')}
CASE = ['unique_id', 'season']


# ------------------------------------------------------------------------------------------------ data and forecasts
class Panel:
    """Prices of one crop by (state, label month), months without a published price, and the interest rate of each state-season."""

    def __init__(self, folder, crop):
        P = pd.read_csv(os.path.join(folder, 'us_panel.csv')); P = P[P.crop == crop]
        self.crop, self.states = crop, sorted(P.unique_id.unique())
        self.base = P.groupby('unique_id').base.first().astype(int).to_dict()
        ym = pd.PeriodIndex(P.ym, freq='M')
        self.actual = {(u, t): y for u, t, y in zip(P.unique_id, ym, P.y)}
        self.gap = {(u, t) for u, t, f in zip(P.unique_id, ym, P.imputed) if f}
        self.price = {(u, self.label(u, t)): y for (u, t), y in self.actual.items()}
        self.missing = {(u, self.label(u, t)) for (u, t) in self.gap}
        f = pd.read_csv(os.path.join(folder, 'fedfunds.csv')); f.columns = ['date', 'v']
        ff = pd.Series(f.v.astype(float).to_numpy() / 100, index=pd.PeriodIndex(pd.to_datetime(f.date), freq='M'))
        self.r = {(u, s): float(ff[pd.Period(f'{s}-{m:02d}', 'M')]) + CREDIT_SPREAD for u, m in self.base.items() for s in range(int(FIRST[:4]), SEASONS[1] + 1)}

    def label(self, u, t):
        return t - (self.base[u] - 5)

    def ratios(self, u, s):
        """The nine sale-month prices of a state-season relative to the harvest-month price, or None if one was not published."""
        t = [pd.Period(f'{s}-05', 'M') + k for k in range(9)]
        a = [self.price.get((u, x)) for x in t]
        return None if any(x is None for x in a) or any((u, x) in self.missing for x in t) else np.array(a) / a[0]

    def reference(self, u, s):
        """Safety-first reference: mean harvest-month price of the previous SF_YEARS seasons, relative to this season's."""
        t = [pd.Period(f'{y}-05', 'M') for y in range(s - SF_YEARS, s)]
        v = [self.price.get((u, x)) for x in t if (u, x) not in self.missing]
        return float(np.mean(v)) / self.price[(u, pd.Period(f'{s}-05', 'M'))] if len(v) == SF_YEARS and all(x is not None for x in v) else None


def load_forecasts(out, N):
    F = pd.read_csv(os.path.join(out, f'us_forecasts_{N.crop}.csv.gz'))
    F['o'] = pd.PeriodIndex(F.origin, freq='M')
    t = [o + int(h) for o, h in zip(F.o, F.h)]
    F['y'] = np.array([np.log(N.actual[(u, b)] / N.actual[(u, a)]) if (u, b) in N.actual else np.nan for u, a, b in zip(F.unique_id, F.o, t)])
    F['masked'] = np.array([(u, a) in N.gap or (u, b) in N.gap for u, a, b in zip(F.unique_id, F.o, t)])
    return F[['model', 'unique_id', 'o', 'h'] + QC + ['y', 'masked']]


def ensemble(F, models=MODELS):
    E = F[F.model.isin(models)]
    n = E.groupby(['unique_id', 'o', 'h']).model.transform('nunique')
    E = E[n == len(models)]
    G = E.groupby(['unique_id', 'o', 'h'], as_index=False).agg({**{c: 'mean' for c in QC}, 'y': 'first', 'masked': 'first'})
    G['model'] = 'ens'
    return G[F.columns]


def advice_quantiles(F1, N, windows=False):
    """F1: every forecast of one forecaster (raw). Returns the quantiles of raw, recal, pr and pr36 (and the other windows) on the
    decision rows (label origins April to December, horizons up to January), with the label month of the origin in column lab."""
    m = F1.model.iloc[0]
    R = SB.recalibrate(F1.reset_index(drop=True))
    E = F1[~F1.masked & F1.y.notna()].copy()
    E['e'] = E.y - E['q0.50']; E['t'] = [o + int(h) for o, h in zip(E.o, E.h)]
    E = E[['model', 'unique_id', 'o', 'h', 't', 'e']]

    def rows(name):
        d = R[R.model == name].copy(); d['lab'] = [N.label(u, o) for u, o in zip(d.unique_id, d.o)]
        d = d[np.array([4 <= l.month <= 12 and h <= 13 - l.month and SEASONS[0] <= l.year <= SEASONS[1] for l, h in zip(d.lab, d.h)])]
        return d.sort_values(['unique_id', 'o', 'h']).reset_index(drop=True)
    raw, rec = rows(m), rows(m + '+R')
    assert np.allclose(raw['q0.50'], rec['q0.50'], atol=1e-12)            # recalibration keeps the median
    out = {'raw': raw, 'recal': rec}
    PR.WINDOWS = {'pr': None, 'pr36': 36, **(OTHER if windows else {})}
    for w, (Q, nmin, nmed) in PR.pr_quantiles(E, raw).items():
        d = raw.copy(); d[QC] = Q; out[w] = d
        assert np.allclose(d['q0.50'], raw['q0.50'], atol=1e-12)          # so does the past-error spread
    return out


def by_case(d):
    """(state, season) -> {label month of the origin: quantiles, rows = horizons}."""
    C = {}
    for (u, o), g in d.groupby(['unique_id', 'lab']):
        C.setdefault((u, o.year), {})[o.month] = g.sort_values('h')[QC].to_numpy()
    return C


# ------------------------------------------------------------------------------------------------ decisions
def certain(prob, med):
    """One number per waiting time: the median times the certainty equivalent (gamma 2) of the past errors around it."""
    return med / (med / prob).mean(axis=1, keepdims=True)


def decisions(Q, N, gammas, extras=True):
    """All sales of one forecaster: rows (way, rule, variant, gamma, state, season, V, k, b, fallback) and the decision months."""
    C = {w: by_case(d) for w, d in Q.items()}
    rows, pts = [], []
    for (u, s) in sorted(C['raw']):
        R = N.ratios(u, s)
        F = {w: C[w].get((u, s), {}) for w in C}
        if R is None or any(len(F[w].get(m_, [])) < 13 - m_ for w in F for m_ in range(5, 13)):
            continue
        r = N.r[(u, s)]
        T = {w: {km: F[w][5 + km][: 8 - km] for km in range(8)} for w in F}
        med = {km: np.exp(T['raw'][km][:, 9:10]) for km in range(8)}
        prob = {w: {km: np.exp(DV.to100(T[w][km])) for km in range(8)} for w in T}
        D = {'median': med, **prob,
             'mean': {km: prob['recal'][km].mean(axis=1, keepdims=True) for km in range(8)},
             'mark36': {km: certain(prob['pr36'][km], med[km]) for km in range(8)}}
        add = lambda w, rule, var, g, V, k, b=np.nan, fb=np.nan: rows.append((w, rule, var, g, u, s, V, k, b, fb))
        b = N.reference(u, s)
        for w in WAYS + [x for x in OTHER if x in prob]:
            for g in ([GAMMA_MAIN] if w not in WAYS or w == 'mark36' else gammas):
                add(w, 'B', 'base', g, *DV.decide(R, D, g, r, LAM, w, 'B', 8))
            if w not in WAYS or w == 'mark36':
                continue
            if b is not None:
                for fb in (['roy', 'median'] if extras else ['roy']):
                    V, k, log = SL.decide_sf_log(R, D, med, r, LAM, w, b, SF_ALPHA, fb)
                    add(w, 'SF', 'base' if fb == 'roy' else 'common fallback', np.nan, V, k, b, float(any(x['fallback'] for x in log)))
            if not extras:
                continue
            DV.C_STORE = 2 * BASE_STORE
            add(w, 'B', 'store2', GAMMA_MAIN, *DV.decide(R, D, GAMMA_MAIN, r, LAM, w, 'B', 8))
            DV.C_STORE = BASE_STORE
            src = F['raw' if w == 'median' else w] if w != 'mean' else None
            if src is not None and (u, pd.Period(f'{s}-04', 'M')) not in N.missing and all(len(src.get(m_, [])) >= 13 - m_ for m_ in range(4, 12)):
                L = {k_: src[4 + k_][: 9 - k_] for k_ in range(8)}
                add(w, 'B', 'lag', GAMMA_MAIN, *EL.decide_lag(R, L, GAMMA_MAIN, r, LAM, 'point' if w == 'median' else 'prob'))
        if extras:                                                       # every decision month, on or off the selling path
            for km in range(8):
                now = DV.value(R[km], km, r, LAM); H = 8 - km
                Vm = np.array([DV.value(R[km] * med[km][h - 1, 0], km + h, r, LAM) for h in range(1, H + 1)])
                act = {'median': bool(now >= Vm.max())}
                for w in ('recal', 'pr36'):
                    eu = [DV.u(DV.value(R[km] * prob[w][km][h - 1], km + h, r, LAM), GAMMA_MAIN).mean() for h in range(1, H + 1)]
                    act[w] = bool(DV.u(np.array([now]), GAMMA_MAIN)[0] >= max(eu))
                j = int(np.argmax(Vm)); q = T['pr36'][km][j]
                pts.append((u, s, km, now, Vm.max(), abs(np.log(max(Vm.max(), 1e-6) / max(now, 1e-6))) / (q[17] - q[1]), act['median'], act['recal'], act['pr36']))
    X = pd.DataFrame(rows, columns=['way', 'rule', 'variant', 'gamma', 'unique_id', 'season', 'V', 'k', 'b', 'fallback']).assign(crop=N.crop)
    return X, pd.DataFrame(pts, columns=['unique_id', 'season', 'km', 'now', 'best_median', 'z', 'sell_median', 'sell_recal', 'sell_pr36']).assign(crop=N.crop)


# ------------------------------------------------------------------------------------------------ season-level comparisons
def stat_of(d, stat):
    """mean: mean realized value; eu: mean utility at gamma 2 (in points, exact at a value of one); ce: certainty equivalent within
    the season; below: share of sales below the reference price. All times 100."""
    g, v = GAMMA_MAIN, d.V.to_numpy(float)
    return 100 * {'mean': v.mean, 'eu': lambda: DV.u(v, g).mean(), 'ce': lambda: DV.u_inv(DV.u(v, g).mean(), g), 'below': lambda: (v < d.b.to_numpy(float) - 1e-12).mean()}[stat]()


def by_season(X, a, b, stat='mean'):
    """Harvest years x crops: stat(way a) - stat(way b) over the states of the crop."""
    A, B_ = X[X.way == a], X[X.way == b]
    ka, kb = [d.set_index(CASE).index.sort_values() for d in (A, B_)]
    assert ka.is_unique and ka.equals(kb)
    T = [d.groupby(['season', 'crop'])[['V', 'b']].apply(lambda g: stat_of(g, stat)).unstack('crop') for d in (A, B_)]
    x = T[0] - T[1]
    assert not x.isna().any().any(), 'a crop without a sale in some harvest year'
    return x.where(x.abs() >= 1e-9, 0.0)


def seasonal(X, a, b, stat='mean'):
    """One number per harvest year: the average over the crops in X."""
    x = by_season(X, a, b, stat).mean(axis=1)
    return x.to_numpy(), list(x.index)


def pick(X, rule='B', variant='base', g=GAMMA_MAIN):
    d = X[(X.rule == rule) & (X.variant == variant)]
    return d[d.gamma == g] if rule == 'B' else d


def case(L, U, m=MARGIN):
    """Row of the table in Section 6 of PROTOCOL.md for the combined interval from L to U, unrounded. Exactly one row applies. An end
    that is exactly -m, 0 or +m does not count as above or below that value."""
    if L > -m:
        if U < m:
            return 2 if L > 0 else 3 if U < 0 else 1
        return 4 if L > 0 else 5
    return 6 if U < 0 else 7


def verdict(d, a, b, m=MARGIN):
    """Reading of a comparison a - b, fixed in advance: number and text of the case."""
    L, U = d['wide90']; c = case(L, U, m); more = f'by more than {m:g} point'
    return f'case {c}: ' + {1: f'equivalent within {m:g} point, direction open', 2: f'equivalent within {m:g} point, {a} slightly ahead', 3: f'equivalent within {m:g} point, {b} slightly ahead',
                            4: f'{a} ahead, {more}' + ('' if L > m else ': open'), 5: f'{a} not worse {more}, equivalence and direction open',
                            6: f'{b} ahead, {more}' + ('' if U < -m else ': open'), 7: 'undecided'}[c]


def left_out(X, Ns):
    """State-seasons of the panel without a sale in the main comparison, with the reason."""
    used = set(map(tuple, pick(X)[CASE].drop_duplicates().to_numpy())); out = []
    for crop, N in Ns.items():
        for u in N.states:
            for s in range(SEASONS[0], SEASONS[1] + 1):
                if (u, s) not in used:
                    out.append(dict(crop=crop, state=u, season=s, reason='a sale month without a published price' if N.ratios(u, s) is None else 'a forecast is missing'))
    return out


def table4(X):
    """Counts over all state-seasons; values averaged like the tests (states, then crops, then harvest years)."""
    out = {}
    for rule, var in [('B', 'base'), ('SF', 'base'), ('SF', 'common fallback')]:
        d = pick(X, rule, var)
        if d.empty:
            continue
        med = d[d.way == 'median'].set_index(CASE).sort_index()
        level = lambda e, st: float(e.groupby(['season', 'crop'])[['V', 'b']].apply(lambda g: stat_of(g, st)).unstack('crop').mean(axis=1).mean())
        for w in [w for w in WAYS if (d.way == w).any()]:
            e = d[d.way == w].set_index(CASE).sort_index(); dk = e.k - med.k
            t = dict(n=len(e), same=int((dk == 0).sum()), earlier=int((dk < 0).sum()), later=int((dk > 0).sum()), seasons_changed=int(dk.ne(0).groupby(level='season').any().sum()),
                     mean_value_pct=level(d[d.way == w], 'mean') - 100, eu_value_pct=level(d[d.way == w], 'eu'), mean_month=float(e.k.mean()))
            if rule == 'SF':
                bl = e.V < e.b - 1e-12
                t.update(below_reference=int(bl.sum()), below_reference_pct=level(d[d.way == w], 'below'), fallback_used=int(e.fallback.sum()),
                         depth_when_below_pct=100 * float((e.b - e.V)[bl].mean()) if bl.any() else None)
            if w != 'median':
                t['vs_median_mean_pp'] = float(seasonal(d, w, 'median')[0].mean()); t['vs_median_eu_pp'] = float(seasonal(d, w, 'median', 'eu')[0].mean())
            out[f'{rule}|{var}|{w}'] = t
    return out


def scores(Qs):
    """Quantile score (x 100), coverage and width of the 80% interval on the decision rows (label origins May to December)."""
    out = {}
    for w in ('raw', 'recal', 'pr', 'pr36'):
        z = []
        for crop, Q in Qs.items():
            d = Q[w]; d = d[~d.masked & d.y.notna() & np.array([l.month >= 5 for l in d.lab])]
            e = d.y.to_numpy()[:, None] - d[QC].to_numpy()
            z.append(pd.DataFrame({'crop': crop, 'season': [l.year for l in d.lab], 'qs': 200 * np.maximum(QL * e, (QL - 1) * e).mean(1),
                                   'cov80': 100.0 * ((e[:, 1] >= 0) & (e[:, 17] <= 0)), 'width80': 100 * (d['q0.90'] - d['q0.10']).to_numpy()}))
        out[w] = pd.concat(z).groupby(['season', 'crop']).mean().groupby('season').mean()
    res = {w: {c: float(z[c].mean()) for c in z} for w, z in out.items()}
    x = out['pr36'].qs - out['recal'].qs
    res['qs pr36 - recal'] = PT.describe(x.to_numpy(), list(x.index)); return res


def screening(P, Ns):
    """Can the median alone tell when the distribution is needed? z = the median gain from waiting, as a share of the 80 percent
    range of recent errors at that waiting time. Each year's cut-off is the smallest z that would have flagged at least
    SCREEN_CATCH of the earlier switches (months in which the median and the model distribution give different advice)."""
    first = SEASONS[0] + SCREEN_TRAIN; rows, caught, switches, flagged, months = [], 0, 0, 0, 0
    P = P.assign(switch=P.sell_median != P.sell_recal)
    for s in range(first, SEASONS[1] + 1):
        past = P[(P.season < s) & P.switch].z
        cut = float(np.quantile(past, SCREEN_CATCH, method='higher')) if len(past) else 0.0
        now = P[P.season == s]; fl = now.z <= cut
        months += len(now); flagged += int(fl.sum()); switches += int(now.switch.sum()); caught += int((now.switch & fl).sum())
        for (crop, u), d in now.assign(fl=fl).groupby(['crop', 'unique_id']):
            N = Ns[crop]; R = N.ratios(u, s); d = d.sort_values('km')
            path = lambda act: next((int(k) for k, a in zip(d.km, act) if a), 8)
            ks = {'screened': path(np.where(d.fl, d.sell_recal, d.sell_median)), 'recal': path(d.sell_recal), 'median': path(d.sell_median)}
            held = d.km <= ks['screened']
            rows += [(w, crop, u, s, DV.value(R[k], k, N.r[(u, s)], LAM), k, int((d.fl & held).sum()), int(held.sum()), cut) for w, k in ks.items()]
    X = pd.DataFrame(rows, columns=['way', 'crop', 'unique_id', 'season', 'V', 'k', 'flagged_on_path', 'months_on_path', 'cut']).assign(b=np.nan)
    k = X.pivot(index=['crop'] + CASE, columns='way', values='k'); sc = X[X.way == 'screened']
    x, se = seasonal(X, 'screened', 'recal')
    return dict(seasons=[first, SEASONS[1]], decision_months=months, flagged=flagged, switches=switches, switches_caught=caught,
                flagged_on_path=int(sc.flagged_on_path.sum()), months_on_path=int(sc.months_on_path.sum()), n=len(k), same_month_as_recal=int((k.screened == k.recal).sum()),
                median_same_month_as_recal=int((k['median'] == k.recal).sum()), last_cut=float(sc.cut.iloc[-1]), screened_minus_recal=PT.describe(x, se, MARGIN))


def calendar(Ns, X):
    """A fixed selling month for each crop: the month with the highest mean realized value over all earlier harvests (from 1977)."""
    main_ = pick(X); rows, month = [], {}
    for crop, N in Ns.items():
        V = {(u, s): [DV.value(R[k], k, N.r[(u, s)], LAM) for k in range(9)] for u in N.states for s in range(int(FIRST[:4]), SEASONS[1] + 1) if (R := N.ratios(u, s)) is not None}
        V = pd.DataFrame.from_dict(V, orient='index'); V.index = pd.MultiIndex.from_tuples(V.index); S = V.groupby(level=1).mean()
        month[crop] = {s: int(np.argmax(S.loc[S.index < s].mean().to_numpy())) for s in range(SEASONS[0], SEASONS[1] + 1)}
        base = main_[(main_.way == 'median') & (main_.crop == crop)]
        rows += [('calendar', crop, u, s, V.loc[(u, s), month[crop][s]], month[crop][s]) for u, s in zip(base.unique_id, base.season)]
    C = pd.concat([pd.DataFrame(rows, columns=['way', 'crop', 'unique_id', 'season', 'V', 'k']), main_[main_.way.isin(['median', 'recal', 'pr36'])][['way', 'crop', 'unique_id', 'season', 'V', 'k']]]).assign(b=np.nan)
    return {'month_by_season': month, **{f'{w} - calendar': PT.describe(*seasonal(C, w, 'calendar'), MARGIN) for w in ('median', 'recal', 'pr36')},
            'calendar_mean_value_pct': float(C[C.way == 'calendar'].groupby(['season', 'crop']).V.mean().unstack('crop').mean(axis=1).mean() * 100 - 100)}


def analyse(X):
    """All registered and descriptive comparisons for the crops in X."""
    main_, sf = pick(X), pick(X, 'SF')
    med = main_[main_.way == 'median']
    J = {'state_seasons': len(med), 'states': {c: int(d.unique_id.nunique()) for c, d in med.groupby('crop')}}
    x, se = seasonal(main_, 'pr36', 'recal')
    J['primary'] = {**PT.describe(x, se, MARGIN, both=True), 'block_ci90': PT.block_ci(x), 'leave_two_out': PT.leave_out(x, se, 2)}
    J['primary']['verdict'] = verdict(J['primary'], 'recent errors', 'the model distribution')
    L, U = J['primary']['wide90']                                       # the largest extra cost at which the model distribution breaks even
    J['primary']['break_even_extra_cost'] = {'points': -J['primary']['mean'], 'range': [-U, -L], 'dollars_for_10000_of_grain': -100 * J['primary']['mean']}
    a, b, m = [main_[main_.way == w].set_index(CASE).k.sort_index() for w in ('pr36', 'recal', 'median')]
    J['primary']['timing'] = dict(same=int((a == b).sum()), recent_earlier=int((a < b).sum()), recent_later=int((a > b).sum()),
                                  cross_vs_median={f'{i},{j}': int(((np.sign(a - m) == i) & (np.sign(b - m) == j)).sum()) for i in (-1, 0, 1) for j in (-1, 0, 1)})
    v = main_.pivot(index=['crop'] + CASE, columns='way', values='V')
    J['by_state_mean_pp'] = {u: {c: 100 * float(x_) for c, x_ in dict(pr36_minus_recal=(d.pr36 - d.recal).mean(), recal_minus_median=(d.recal - d['median']).mean()).items()} for u, d in v.groupby(level='unique_id')}
    s1, _ = seasonal(main_, 'recal', 'median'); s2, _ = seasonal(main_, 'pr36', 'pr')
    s3, fs = seasonal(sf, 'median', 'recal', 'below'); s4, _ = seasonal(pick(X, 'SF', 'common fallback'), 'median', 'recal', 'below')
    d1, d2, d3, d4 = PT.describe(s1, se, MARGIN, both=True), PT.describe(s2, se, MARGIN, both=True), PT.describe(s3, fs, both=True), PT.describe(s4, fs, both=True)
    d1['verdict'] = verdict(d1, 'the model distribution', 'the median')
    p = {'S1 recal - median: equivalent within 1 point': max(d1['p_both']['above_minus_margin'], d1['p_both']['below_plus_margin']), 'S2 pr36 - pr above zero': d2['p_both']['above_zero'],
         'S3 rule SF, sales below reference: median - recal above zero': d3['p_both']['above_zero'], 'S4 the same with one common fallback': d4['p_both']['above_zero']}
    J['secondary'] = {'p': p, 'p_holm': PT.holm(p), 'S1': d1, 'S2': d2, 'S3': d3, 'S4': d4}
    half = (SEASONS[0] + SEASONS[1]) // 2
    sets = [('base', main_, 'mean'), ('expected utility, gamma 2', main_, 'eu'), ('certainty equivalent by season', main_, 'ce'),
            ('one-month lag', pick(X, variant='lag'), 'mean'), ('storage cost doubled', pick(X, variant='store2'), 'mean')]
    sets += [(f'gamma {g}', pick(X, g=g), 'mean') for g in GAMMAS if g != GAMMA_MAIN]
    sets += [(f'harvests {SEASONS[0]}-{half}', main_[main_.season <= half], 'mean'), (f'harvests {half + 1}-{SEASONS[1]}', main_[main_.season > half], 'mean'),
             ('rule SF', sf, 'mean'), ('rule SF, common fallback', pick(X, 'SF', 'common fallback'), 'mean')]
    rob = {}
    for lab, d, stat in sets:
        for c, (p1, p2) in MAIN.items():
            if {p1, p2} <= set(d.way):
                rob[f'{lab}|{c}'] = PT.describe(*seasonal(d, p1, p2, stat), MARGIN)
    for w in [x for x in OTHER if (main_.way == x).any()]:
        rob[f'errors of {OTHER[w]} months|{w} - recal'] = PT.describe(*seasonal(main_, w, 'recal'), MARGIN)
        rob[f'errors of {OTHER[w]} months|{w} - median'] = PT.describe(*seasonal(main_, w, 'median'), MARGIN)
    rob['all past errors|pr - recal'] = PT.describe(*seasonal(main_, 'pr', 'recal'), MARGIN)
    for var in ('base', 'common fallback'):
        d = pick(X, 'SF', var)
        for c, (p1, p2) in {'median - recal': ('median', 'recal'), 'median - pr36': ('median', 'pr36'), 'recal - pr36': ('recal', 'pr36')}.items():
            rob[f'rule SF, sales below reference, {var}|{c}'] = PT.describe(*seasonal(d, p1, p2, 'below'))
    J['robustness'] = rob; J['table4'] = table4(X)
    q = main_[main_.way == 'mark36'].set_index(CASE).k.sort_index()
    J['one_number_markdown'] = dict(same_month_as_pr36=int((q == a).sum()), n=len(q), mean_difference=float(seasonal(main_, 'mark36', 'pr36')[0].mean()))
    return J


def main(folder=None, crops=None):
    folder = folder or os.path.join(HERE, 'data')
    out = os.path.join(os.path.dirname(folder), 'results') if os.path.basename(folder) == 'data' else folder
    Ns, Qs, rows, points, single = {}, {}, [], [], {m: [] for m in MODELS}
    for crop in (crops or CROPS):
        N = Ns[crop] = Panel(folder, crop); F = load_forecasts(out, N)
        Qs[crop] = advice_quantiles(ensemble(F), N, windows=True)
        X, pts = decisions(Qs[crop], N, GAMMAS); rows.append(X); points.append(pts)
        for m in MODELS:                                                # descriptive: the same comparison for each single model
            single[m].append(decisions(advice_quantiles(F[F.model == m], N), N, [GAMMA_MAIN], extras=False)[0])
        print(crop, 'done', flush=True)
    X, P = pd.concat(rows, ignore_index=True), pd.concat(points, ignore_index=True)
    J = {'all crops': analyse(X)}
    J['all crops'].update(scores=scores(Qs), screening=screening(P, Ns), calendar=calendar(Ns, X),
                          single_models={m: {c: PT.describe(*seasonal(pick(pd.concat(d)), p1, p2), MARGIN) for c, (p1, p2) in MAIN.items()} for m, d in single.items()})
    J['all crops']['left_out'] = left_out(X, Ns)
    if len(Ns) > 1:
        J.update({crop: analyse(X[X.crop == crop]) for crop in Ns})
    pd.concat([X.assign(forecaster='ens')] + [d.assign(forecaster=m) for m in MODELS for d in single[m]], ignore_index=True).to_csv(os.path.join(out, 'us_rows.csv.gz'), index=False, compression='gzip', float_format='%.8f')
    P.to_csv(os.path.join(out, 'us_points.csv.gz'), index=False, compression='gzip', float_format='%.8f')
    json.dump(J, open(os.path.join(out, 'us_results.json'), 'w'), indent=1)
    show(J)


def line(v):
    return f"{v['mean']:+.2f} ({v['ci90'][0]:+.2f} to {v['ci90'][1]:+.2f})"


def show(J):
    for name, j in J.items():
        p, s, e = j['primary'], j['secondary'], j['primary']['p_both']
        print(f"\n=== {name}: states {j['states']}, {j['state_seasons']} state-seasons, {p['n']} harvest years")
        print(f"{'PRIMARY' if name == 'all crops' else 'same comparison, descriptive'}: recent errors - model distribution {line(p)} points; studentized bootstrap {p['boot_t90'][0]:+.2f} to {p['boot_t90'][1]:+.2f}; combined {p['wide90'][0]:+.3f} to {p['wide90'][1]:+.3f}; block bootstrap {p['block_ci90'][0]:+.2f} to {p['block_ci90'][1]:+.2f}; median year {p['median']:+.2f}; years +/-/0: {p['positive']}/{p['negative']}/{p['zero']}")
        print(f"  larger of the two p-values: not worse by more than the margin {e['above_minus_margin']:.4f}; recent errors ahead {e['above_zero']:.4f}; below +margin {e['below_plus_margin']:.4f}; model distribution ahead {e['below_zero']:.4f}; READING: {p['verdict']}")
        print(f"  mean without one year {p['leave_one_out']['min']:+.2f} to {p['leave_one_out']['max']:+.2f}, without two years {p['leave_two_out']['min']:+.2f} to {p['leave_two_out']['max']:+.2f}; largest extra cost at which the model distribution breaks even {p['break_even_extra_cost']['points']:+.2f} points ({p['break_even_extra_cost']['range'][0]:+.2f} to {p['break_even_extra_cost']['range'][1]:+.2f})")
        if 'left_out' in j:
            print(f"  state-seasons left out: {len(j['left_out'])}", j['left_out'][:12])
        print('  sale months:', p['timing'])
        for k in s['p']:
            print(f"  {k}: p {s['p'][k]:.4f}, Holm {s['p_holm'][k]:.4f}")
        print(f"  S1 {line(s['S1'])}: {s['S1']['verdict']}; S2 {line(s['S2'])}; S3 {line(s['S3'])}; S4 {line(s['S4'])}")
        print(pd.DataFrame(j['table4']).T.astype(float).round(2).to_string())
        print('\n'.join(f'  {k}: {line(v)}' for k, v in j['robustness'].items()))
        print('  one number per wait:', j['one_number_markdown'])
        if 'scores' in j:
            print('  scores:', {w: {a: round(b, 2) for a, b in v.items()} for w, v in j['scores'].items() if ' - ' not in w}, '| pr36 - recal', line(j['scores']['qs pr36 - recal']))
            print('  screening:', {k: v for k, v in j['screening'].items() if k != 'screened_minus_recal'}, '| screened - recal', line(j['screening']['screened_minus_recal']))
            print('  calendar:', {k: (line(v) if isinstance(v, dict) else v) for k, v in j['calendar'].items() if k != 'month_by_season'})
            print('\n'.join(f'  single {m}|{c}: {line(v)}' for m, d in j['single_models'].items() for c, v in d.items()))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2].split(',') if len(sys.argv) > 2 else None)
