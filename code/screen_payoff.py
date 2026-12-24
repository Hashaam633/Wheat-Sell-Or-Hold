"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 12): what the screen of theory_checks.py would lose.

The screen flags a decision month when the median's best gain from waiting is small relative to the 10-to-90 percent range of the forecaster's
recent errors at that waiting time. The cut-off of a season is the one that would have flagged 95 percent of the earlier months in which the median
and the distribution act differently (24 forecasters pooled; first use 2016). Here the adviser follows the distribution in flagged months and the
median in all others, and sells accordingly.
Compared with following the distribution every month: sale months that differ, value (seasons weighted equally), largest single loss and gain, and
the share of flagged months on the way to the sale. The time of the full calculation is measured on the machine that runs the script and printed; it
is stored only if results/screen_timing.json does not exist, because it differs from run to run.
Output: results/screen_payoff.json, results/screen_payoff_cases.csv (the ensemble's sales that differ), results/screen_timing.json (see above)
"""
import json
import os
import time

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import point_risk as PR
from paths import RESULTS

G, CATCH, FIRST = 2, 0.95, 2016
BASE = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
SPREAD, LAM = DV.COSTS['base']


def main():
    D, price, pol = DV.load(); D = D[D.unique_id.isin(DV.PRIMARY)]; E = PR.past_errors(); PR.WINDOWS = {'pr36': 36}
    allc = {k: v for k, v in DV.build_cases(D[D.model.isin(BASE + [b + '+R' for b in BASE])], price).items() if 2013 <= k[2] <= 2025}
    rows, real, clock = [], {}, {'median': 0.0, 'distribution': 0.0}
    for m in BASE:
        dm = D[D.model == m].reset_index(drop=True); q36 = dm.copy(); q36[DV.QC] = PR.pr_quantiles(E[E.model == m], dm)['pr36'][0]; c36 = DV.build_cases(q36, price)
        for f in (m, m + '+R'):
            for (g, u, s), (R, F) in allc.items():
                if g != f:
                    continue
                r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; real[(u, s)] = [DV.value(R[k], k, r, LAM) for k in range(9)]
                for km, q in F.items():
                    now = DV.value(R[km], km, r, LAM); t = time.perf_counter()
                    Vm = np.array([DV.value(R[km] * np.exp(q[h - 1, 9]), km + h, r, LAM) for h in range(1, 9 - km)]); clock['median'] += time.perf_counter() - t; t = time.perf_counter()
                    d = np.exp(DV.to100(q)); eu = max(DV.u(DV.value(R[km] * d[h - 1], km + h, r, LAM), G).mean() for h in range(1, 9 - km)); clock['distribution'] += time.perf_counter() - t
                    j = int(Vm.argmax()); w = c36[(m, u, s)][1][km][j]
                    rows.append((f, u, s, km, abs(np.log(max(Vm.max(), 1e-6) / max(now, 1e-6))) / (w[17] - w[1]), bool(now >= Vm.max()), bool(DV.u(np.array([now]), G)[0] >= eu)))
    P = pd.DataFrame(rows, columns=['model', 'unique_id', 'season', 'km', 'z', 'sell_median', 'sell_dist']); P['switch'] = P.sell_median != P.sell_dist; parts = []
    for s in range(FIRST, 2026):
        past = P[(P.season < s) & P.switch].z; cut = float(np.quantile(past, CATCH, method='higher')); now = P[P.season == s]; parts.append(now.assign(flag=now.z <= cut, cut=cut))
    P = pd.concat(parts); T = json.load(open(RESULTS + 'theory_checks.json'))['screen']; sel = {'24 forecasters': P, 'recalibrated ensemble': P[P.model == 'ens+R']}
    for a, b in (('24 forecasters', '24 forecasters'), ('recalibrated ensemble', 'ens+R')):                    # the screen of v1.22
        assert len(sel[a]) == T[b]['decisions'] and int(sel[a].switch.sum()) == T[b]['switches'] and int((sel[a].switch & sel[a].flag).sum()) == T[b]['switches_caught']
    P['sell_screen'] = np.where(P.flag, P.sell_dist, P.sell_median); out = []
    for (f, u, s), d in P.sort_values('km').groupby(['model', 'unique_id', 'season']):
        k = {w: next((int(a) for a, b in zip(d.km, d[c]) if b), 8) for w, c in (('median', 'sell_median'), ('distribution', 'sell_dist'), ('screen', 'sell_screen'))}
        held = d[d.km <= k['screen']]; out.append(dict(model=f, unique_id=u, season=s, **{f'k_{w}': v for w, v in k.items()}, **{f'V_{w}': real[(u, s)][v] for w, v in k.items()}, months_on_path=len(held), flagged_on_path=int(held.flag.sum())))
    X = pd.DataFrame(out); J = {'first season': FIRST}; ms = {w: 1000 * v / len(rows) for w, v in clock.items()}; print('milliseconds per decision month', ms)
    if not os.path.exists(RESULTS + 'screen_timing.json'):
        json.dump(ms, open(RESULTS + 'screen_timing.json', 'w'), indent=1)
    for lab, d in (('24 forecasters', X), ('recalibrated ensemble', X[X.model == 'ens+R'])):
        x = 100 * (d.V_screen - d.V_distribution); y = x.groupby(d.season).mean().where(lambda v: v.abs() > 1e-9, 0.0); z = (100 * (d.V_median - d.V_distribution)).groupby(d.season).mean(); q = sel[lab]
        J[lab] = {'sales': len(d), 'decision months': len(q), 'flagged': int(q.flag.sum()), 'flagged_pct': 100 * float(q.flag.mean()), 'months in which median and distribution differ': int(q.switch.sum()), 'of these flagged': int((q.switch & q.flag).sum()),
                  'months on the way to the sale': int(d.months_on_path.sum()), 'flagged on the way': int(d.flagged_on_path.sum()), 'sale month differs from the distribution': int((d.k_screen != d.k_distribution).sum()), 'median differs from the distribution': int((d.k_median != d.k_distribution).sum()),
                  'screen minus distribution, points': float(y.mean()), 'median minus distribution, points': float(z.mean()), 'largest loss': float(min(x.min(), 0.0)), 'largest gain': float(max(x.max(), 0.0)), 'by season': {int(a): float(b) for a, b in y.items()}}
        if lab == 'recalibrated ensemble':
            J[lab]['ci90'] = list(PT.ci(y.to_numpy()))
            d[(d.k_screen != d.k_distribution) | (d.k_median != d.k_distribution)].assign(screen_minus_distribution=x).to_csv(RESULTS + 'screen_payoff_cases.csv', index=False, float_format='%.6f')
            print(d[(d.k_screen != d.k_distribution) | (d.k_median != d.k_distribution)].assign(diff=x).round(4).to_string(index=False))
    json.dump(J, open(RESULTS + 'screen_payoff.json', 'w'), indent=1); print(json.dumps(J, indent=1))


if __name__ == '__main__':
    main()
