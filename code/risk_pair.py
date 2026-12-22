"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 1, before it was run): the two ways of describing risk
that Table 4 compares only through the median, compared directly.

  recent errors   pr36: the ensemble's median plus the spread of its own errors from origins in the previous 36 months
  distribution    recal: the recalibrated distribution of the same ensemble
Same median, same markets, prices, costs and rule (rule B, gamma 2, base costs), 60 matched market-seasons. All past errors ('pr')
are shown next to the recent ones. Season numbers are means over markets; tests and intervals flip the signs of whole seasons
(paired_tests.py; exact, 2^13 patterns). Stress: gamma 0, 1 and 4; error windows of 24, 36, 48 and 60 months and all errors;
decisions taken one month before the sale (execution_lag.py).
Checks: 60 complete pairs; identical medians; stored rows reproduced; errors only from targets already observed.
Outputs: results/risk_pair.json, results/risk_pair_rows.csv (one row per market-season and way)
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import execution_lag as EL
import paired_tests as PT
import point_risk as PR
from paths import RESULTS

G, MARGIN = 2, 1.0
WINDOWS = {'pr24': 24, 'pr36': 36, 'pr48': 48, 'pr60': 60, 'pr': None}
KEY = ['unique_id', 'season']
SPREAD, LAM = DV.COSTS['base']


def certain(prob, med):
    """One number per waiting time: the median times the certainty equivalent (gamma 2) of the past errors around it."""
    return med / (med / prob).mean(axis=1, keepdims=True)


def reading(d, m=MARGIN):
    lo, hi = d['ci90']
    if lo > -m and hi < m:
        return 'equivalent within the margin'
    if lo > 0:
        return 'recent errors better'
    if lo > -m:
        return 'recent errors not worse by more than the margin'
    if hi < 0:
        return 'the distribution better'
    return 'undecided'


def season_diff(X, a, b, stat):
    f = (lambda v: 100 * v.mean()) if stat == 'mean' else (lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), G).mean(), G))
    A, B_ = [X[X.way == w].groupby('season').V.apply(f) for w in (a, b)]
    x = A - B_
    return x.where(x.abs() >= 1e-6, 0.0)                               # stored values have 8 decimals


def compare(X, a, b, stat='mean'):
    x = season_diff(X, a, b, stat); lab = list(x.index); v = x.to_numpy()
    d = PT.describe(v, lab, MARGIN); d['p_two_sided'] = min(1.0, 2 * min(d['p_greater'], d['p_less']))
    d['leave_two_out'] = {k: z for k, z in PT.leave_out(v, lab, 2).items() if k != 'without'}
    d['without_2025'] = float(x.drop(2025).mean()); d['reading'] = reading(d)
    return d




def main():
    # ---- quantiles of every way on the decision rows (origins May-December, horizons to January) and on the April origins (lag)
    D, price, pol = DV.load()
    E = PR.past_errors(); E = E[E.model == 'ens']
    A, *_ = EL.april_forecasts()
    keep = lambda d, m: d[(d.model == m) & d.unique_id.isin(DV.PRIMARY)].reset_index(drop=True)
    PR.WINDOWS = WINDOWS
    Q, QA, n_err = {}, {}, {}
    for name, src, store in [('main', D, Q), ('april', A, QA)]:
        raw, rec = keep(src, 'ens'), keep(src, 'ens+R')
        k = ['unique_id', 'o', 'h']; raw, rec = raw.sort_values(k).reset_index(drop=True), rec.sort_values(k).reset_index(drop=True)
        assert np.allclose(raw['q0.50'], rec['q0.50'], atol=1e-12)
        store['raw'], store['recal'] = raw, rec
        for w, (q, nmin, nmed) in PR.pr_quantiles(E, raw).items():
            d = raw.copy(); d[DV.QC] = q; store[w] = d; n_err[f'{name}|{w}'] = {'min': nmin, 'median': nmed}
            assert np.allclose(d['q0.50'], raw['q0.50'], atol=1e-12)     # the center is unchanged
    cases = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q.items()}
    lag = {w: EL.build_cases(Q[w].assign(model=w), QA[w].assign(model=w), price) for w in Q}

    rows, one = [], []
    for (_, u, s) in sorted(cases['raw']):
        if not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD
        R = cases['raw'][('raw', u, s)][0]
        med = {km: np.exp(q[:, 9:10]) for km, q in cases['raw'][('raw', u, s)][1].items()}
        dist = {w: {km: np.exp(DV.to100(q)) for km, q in cases[w][(w, u, s)][1].items()} for w in cases}
        dist['median'] = med
        dist['mark36'] = {km: certain(dist['pr36'][km], med[km]) for km in med}
        for w in ['median', 'raw', 'recal', *WINDOWS, 'mark36']:
            for g in ([G] if w == 'mark36' else DV.GAMMAS):
                V, k = DV.decide(R, dist, g, r, LAM, w, 'B', 8); rows.append((w, 'base', g, u, s, V, k))
        for km in med:
            one += [(u, s, km, h, float(1 - (dist['mark36'][km][h - 1] / med[km][h - 1])[0])) for h in range(1, 9 - km)]
        for w in ['median', 'raw', 'recal', *WINDOWS]:
            src = 'raw' if w == 'median' else w
            V, k = EL.decide_lag(R, lag[src][(src, u, s)][1], G, r, LAM, 'point' if w == 'median' else 'prob'); rows.append((w, 'lag', G, u, s, V, k))
    X = pd.DataFrame(rows, columns=['way', 'timing', 'gamma', 'unique_id', 'season', 'V', 'k'])
    X['V'] = X.V.round(8)

    # ---- checks against the stored rows
    W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz')
    B0 = X[(X.timing == 'base') & (X.gamma == G)]
    for w in ['median', 'raw', 'recal', 'pr', 'pr36']:
        a, b = B0[B0.way == w].set_index(KEY).sort_index(), W[W.way == w].set_index(KEY).sort_index()
        assert len(a) == len(b) == 60 and a.index.equals(b.index) and (a.k == b.k_B).all() and np.abs(a.V - b.V_B).max() < 2e-8, w
    L0 = pd.read_csv(RESULTS + 'execution_lag_rows.csv.gz'); L0 = L0[(L0.gamma == G) & L0.unique_id.isin(DV.PRIMARY)]
    for w, (m, form) in {'median': ('ens+R', 'point'), 'recal': ('ens+R', 'prob')}.items():
        a = X[(X.timing == 'lag') & (X.way == w)].set_index(KEY).sort_index(); b = L0[(L0.model == m) & (L0.form == form)].set_index(KEY).sort_index()
        assert a.index.equals(b.index) and (a.k == b.k).all(), ('lag', w)

    # ---- the direct pair
    J = {'n_pairs': 60, 'margin': MARGIN, 'errors_used': n_err, 'window_definition': 'forecast origins in the months before the decision; target month observed'}
    p = {w: B0[B0.way == w].set_index(KEY).sort_index() for w in B0.way.unique()}
    for a in ('pr36', 'pr'):
        ka, kb, km_ = p[a].k, p['recal'].k, p['median'].k
        dk = ka - kb
        t = dict(same=int((dk == 0).sum()), earlier=int((dk < 0).sum()), later=int((dk > 0).sum()), months_gained_total=int(dk.sum()), months_gained_mean=float(dk.mean()),
                 months_when_different=float(dk[dk != 0].mean()), seasons_with_change=int(dk.ne(0).groupby(level='season').any().sum()),
                 cross_vs_median={f'{i}|{j}': int(((np.sign(ka - km_) == i) & (np.sign(kb - km_) == j)).sum()) for i in (-1, 0, 1) for j in (-1, 0, 1)})
        dv = 100 * (p[a].V - p['recal'].V); ch = dk != 0
        dec = []
        for s, d in dv.groupby(level='season'):
            c = ch.xs(s, level='season').to_numpy(); v = d.to_numpy()
            assert np.abs(v[~c]).max(initial=0) < 1e-5                    # the same month earns the same value
            dec.append(dict(season=int(s), markets=len(v), changed=int(c.sum()), share_changed=float(c.mean()), mean_when_changed=float(v[c].mean()) if c.any() else None, mean=float(v.mean())))
            assert abs(dec[-1]['mean'] - (dec[-1]['share_changed'] * dec[-1]['mean_when_changed'] if c.any() else 0.0)) < 1e-5
        J[f'{a} - recal'] = {'timing': t, 'mean': compare(B0, a, 'recal', 'mean'), 'ce': compare(B0, a, 'recal', 'ce'), 'by_season': dec,
                             'cases': [dict(market=u.split('_')[-1], season=int(s), k_median=int(km_[(u, s)]), k_recent=int(ka[(u, s)]), k_recal=int(kb[(u, s)]), diff_pp=float(dv[(u, s)])) for u, s in dk.index[ch]]}
    # reconcile with Table 4: the direct means equal the differences of the two columns measured against the median
    T = json.load(open(RESULTS + 'risk_information.json'))['rules']['B']
    for c, key in (('mean', 'ar_mean_pp'), ('ce', 'ce_mean_pp')):
        assert abs(J['pr36 - recal'][c]['mean'] - (T['pr36'][key] - T['recal'][key])) < 1e-5, c
    J['reconciled_with_table4'] = True

    # ---- stress: preferences, timing, windows
    J['stress'] = {}
    for g in DV.GAMMAS:
        d = X[(X.timing == 'base') & (X.gamma == g)]
        for a in WINDOWS:                                                 # every window at every risk aversion
            J['stress'][f'gamma {g}|{a} - recal'] = compare(d, a, 'recal', 'mean')
    d = X[X.timing == 'lag']
    for a, b in (('pr36', 'recal'), ('pr', 'recal'), ('pr36', 'median'), ('recal', 'median')):
        k = d.pivot(index=KEY, columns='way', values='k')
        J['stress'][f'one-month lag|{a} - {b}'] = {**compare(d, a, b, 'mean'), 'ce': compare(d, a, b, 'ce'), 'same_month': int((k[a] == k[b]).sum())}
    k = B0.pivot(index=KEY, columns='way', values='k')
    for w in WINDOWS:
        J['stress'][f'window {w}|{w} - recal'] = {**compare(B0, w, 'recal', 'mean'), 'ce': compare(B0, w, 'recal', 'ce'), 'same_month': int((k[w] == k.recal).sum())}
        J['stress'][f'window {w}|{w} - median'] = {**compare(B0, w, 'median', 'mean'), 'ce': compare(B0, w, 'median', 'ce'), 'same_month': int((k[w] == k['median']).sum()),
                                                     'earlier': int((k[w] < k['median']).sum()), 'later': int((k[w] > k['median']).sum())}
    # ---- one number per waiting time
    O = pd.DataFrame(one, columns=['unique_id', 'season', 'km', 'h', 'markdown'])
    J['one_number'] = {'same_month_as_pr36': int((k.mark36 == k.pr36).sum()), 'n': 60,
                       'markdown_pct_by_wait': {int(h): {'median': 100 * float(v.median()), 'min': 100 * float(v.min()), 'max': 100 * float(v.max())} for h, v in O.groupby('h').markdown},
                       'markdown_pct_by_season_wait4': {int(s): 100 * float(v.mean()) for s, v in O[(O.h == 4) & (O.km <= 4)].groupby('season').markdown}}
    X.to_csv(RESULTS + 'risk_pair_rows.csv', index=False, float_format='%.8f')
    json.dump(J, open(RESULTS + 'risk_pair.json', 'w'), indent=1)

    line = lambda v: f"{v['mean']:+.2f} ({v['ci90'][0]:+.2f} to {v['ci90'][1]:+.2f}), p two-sided {v['p_two_sided']:.3f}, +/-/0 {v['positive']}/{v['negative']}/{v['zero']}, without 2025 {v['without_2025']:+.2f}, {v['reading']}"
    for a in ('pr36', 'pr'):
        q = J[f'{a} - recal']; print(f'== {a} - recal', q['timing']); print('  mean', line(q['mean'])); print('  ce  ', line(q['ce']))
        print('  leave one out', round(q['mean']['leave_one_out']['min'], 2), round(q['mean']['leave_one_out']['max'], 2), '| two out', {x: round(y, 2) for x, y in q['mean']['leave_two_out'].items()})
    print(pd.DataFrame(J['pr36 - recal']['by_season']).round(3).to_string(index=False)); print(pd.DataFrame(J['pr36 - recal']['cases']).round(2).to_string(index=False))
    for name, v in J['stress'].items():
        print(f'{name}: {line(v)}', f"same {v['same_month']}" if 'same_month' in v else '', f"CE {v['ce']['mean']:+.2f}" if 'ce' in v else '')
    print(json.dumps(J['one_number']))


if __name__ == '__main__':
    main()
