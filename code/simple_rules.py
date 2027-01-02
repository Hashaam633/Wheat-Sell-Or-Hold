"""
Exploratory (added in v1.38; defined in docs/analysis_spec_v1.38.md before this program was written; a review of v1.37 had already shown the numbers for Pakistan and the first three U.S. crops): does a
farmer who first avoids a sale below a reference price need a description of the risk, or is a simple rule enough?

Ways to decide, all at the costs of the paper, from the harvest month (k = 0) to eight months later:
  M        the median treated as certain (both fallbacks give the same sale)
  D own    the recalibrated distribution, fallback: the month with the lowest chance of a sale below the reference (Roy)
  D shared the recalibrated distribution, fallback: the month with the highest value at the median (the same for every way)
  R own, R shared   the median with its errors of the last 36 months, with the two fallbacks
  A        median and target price: sell in the first month in which the value of a sale is at or above the reference; in any other month follow the median's advice
  B        target price only: sell in the first month in which the value of a sale is at or above the reference, otherwise in the last month; no forecast
  A 10, A 20, A 30  as A, but the sale is forced only while the value is less than 10, 20 or 30 percent above the reference (the review tried these too)
  B 2, B 4          as B, but the last month is two or four months after the harvest month (the same)
  harvest  sale in the harvest month
Data: Pakistan (60 market-seasons, cost of production), the first three U.S. crops (sales of U3 and U4, mean harvest price of the five previous years) and the four new U.S. crops with the same rule. THE PROTOCOL OF THE SECOND TEST
DOES NOT CONTAIN THIS: it is a description that was added after its result.
Measures: percent of sales below the reference, average shortfall (zero for a sale at or above it), average revenue over a sale at harvest; states, then crops, then harvests (Pakistan: markets, then harvests).
Usage: python code/simple_rules.py          (the second test has its own settings, so each part runs in a process of its own)
Outputs: results/simple_rules.json, results/simple_rules_sales.csv.gz
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
PARTS = {'Pakistan': 'pakistan', 'first three crops': 'first', 'four new crops': 'second'}
DIST = {'D own': ('recal', 'roy'), 'D shared': ('recal', 'median'), 'R own': ('pr36', 'roy'), 'R shared': ('pr36', 'median')}
WAYS = ['M', *DIST, 'A', 'B', 'A 10', 'A 20', 'A 30', 'B 2', 'B 4', 'harvest']
MEASURES = {'below': lambda V, b: 100.0 * (V < b - 1e-12), 'shortfall': lambda V, b: 100 * np.maximum(b - V, 0), 'revenue': lambda V, b: 100 * (V - 1)}
PAIRS = [('D shared', 'A'), ('D own', 'B'), ('M', 'A'), ('M', 'B'), ('M', 'D own'), ('M', 'D shared'), ('R shared', 'A'), ('R own', 'B'), ('D shared', 'A 10'), ('D shared', 'A 20'), ('D shared', 'A 30'), ('D own', 'B 2'), ('D own', 'B 4')]
MAIN = PAIRS[:2]


def target(value, med, b, band=None, last=8, forecast=True):
    """Rules A (forecast=True) and B. value(ratio, k): value of a sale in month k; value(None, k) at the price of that month. med[k][h - 1]: median price ratio h months after month k."""
    for k in range(last):
        v = value(None, k)
        if v >= b and (band is None or v < (1 + band) * b):
            return v, k
        if forecast and v >= max(value(med[k][h - 1], k, h) for h in range(1, 9 - k)):
            return v, k
    return value(None, last), last


def sales(cases, alpha=0.10, scale=1.0, ways=WAYS):
    """cases: (group, place, season, prices of the nine months, rate, loss, reference, draws of each way, medians). One row for each case: value and month for every way."""
    import decisions_v3 as DV
    import safety_first_log as SL
    rows = []
    for g, u, s, R, r, lam, b0, draws, med in cases:
        b = b0 * scale; value = lambda ratio, k, h=0: float(DV.value(R[k] if ratio is None else R[k] * ratio, k + h, r, lam)); m = {k: z[:, 0] for k, z in med.items()}; row = {'group': g, 'place': u, 'season': s, 'b': b}
        for w in ways:
            if w == 'M':
                V, k, _ = SL.decide_sf_log(R, {'m': med}, med, r, lam, 'm', b, alpha, 'median')
            elif w in DIST:
                V, k, _ = SL.decide_sf_log(R, draws, med, r, lam, DIST[w][0], b, alpha, DIST[w][1])
            elif w == 'harvest':
                V, k = value(None, 0), 0
            elif w[0] == 'A':
                V, k = target(value, m, b, band=int(w[2:]) / 100 if len(w) > 1 else None)
            else:
                V, k = target(value, m, b, last=int(w[2:]) if len(w) > 1 else 8, forecast=False)
            row['V ' + w], row['k ' + w] = float(V), int(k)
        rows.append(row)
    return pd.DataFrame(rows)


def yearly(X, w, name):
    """One number for each harvest: the average over the places of a group, then over the groups that have a place in this harvest."""
    x = pd.Series(MEASURES[name](X['V ' + w].to_numpy(), X.b.to_numpy()), index=pd.MultiIndex.from_frame(X[['season', 'group']]))
    return x.groupby(level=[0, 1]).mean().groupby(level=0).mean()


def compare(X, pairs, both):
    import paired_tests as PT
    out = {}
    for a, b in pairs:
        for name in MEASURES:
            x = yearly(X, a, name) - yearly(X, b, name); x = x.where(x.abs() >= 1e-9, 0.0); o = PT.describe(x.to_numpy(), x.index, both=both)
            out.setdefault(f'{a} - {b}', {})[name] = {k: o[k] for k in ('mean', 'n', 'ci90', 'boot_t90', 'wide90', 'positive', 'negative', 'zero') if k in o}
        out[f'{a} - {b}']['another month, percent of sales'] = float(100 * (X['k ' + a] != X['k ' + b]).mean())
    return out


def levels(X):
    return {w: {**{n: float(yearly(X, w, n).mean()) for n in MEASURES}, 'sales below the reference': int((X['V ' + w] < X.b - 1e-12).sum())} for w in WAYS}


# ------------------------------------------------------------------------------------------------ the three parts
def pakistan():
    import decisions_v3 as DV
    import rebuild_ways as RW
    import score_benchmark as SB
    from paths import COMPILED, RESULTS
    _, price, pol = DV.load(); Q = RW.quantiles(SB.load()); C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv'); cost = dict(zip(C.season, C.cost_market_with_rent_rs40kg))
    F = {w: DV.build_cases(Q[w].assign(model=w), price) for w in ('raw', 'recal', 'pr36')}; spread, lam = DV.COSTS['base']; cases = []
    for _, u, s in sorted(F['raw']):
        may = pd.Period(f'{s}-05', 'M'); q = F['raw'][('raw', u, s)][1]
        cases.append(('wheat', u, s, F['raw'][('raw', u, s)][0], pol.get(may) + spread, lam, cost[s] / price[(u, may)], {w: {k: np.exp(DV.to100(z)) for k, z in F[w][(w, u, s)][1].items()} for w in ('recal', 'pr36')}, {k: np.exp(z[:, 9:10]) for k, z in q.items()}))
    X = sales(cases); key = ['unique_id', 'season']
    W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz'); own = lambda w: W[W.way == w].set_index(key).V_SF; A = pd.read_csv(RESULTS + 'safety_first_audit_rows.csv'); A = A[(A.setting == 'main') & (A.fallback == 'median')]
    at = pd.MultiIndex.from_frame(X[['place', 'season']]); stored = {'M': own('median'), 'D own': own('recal'), 'R own': own('pr36'), 'D shared': A[A.way == 'recal'].set_index(key).V, 'R shared': A[A.way == 'pr36'].set_index(key).V}
    return X, {w: float(np.abs(v.reindex(at).to_numpy() - X['V ' + w].to_numpy()).max()) for w, v in stored.items()}, None


def states(which):
    """The state-seasons of one of the two U.S. tests that have a reference price."""
    sys.path.insert(0, os.path.join(ROOT, 'external_us2'))
    import settings
    C = settings.install(which)
    import decisions_v3 as DV
    import us_test as UT
    folder = os.path.join(ROOT, 'external_us' if which == 'first' else 'external_us2'); E0 = pd.read_csv(os.path.join(folder, 'results', 'us_ensemble.csv.xz' if which == 'first' else 'ensemble.csv.xz'))
    E0.columns = ['unique_id', 'origin', 'h'] + UT.QC; cases, other = [], []
    for c in C.CROPS:
        N = UT.Panel(os.path.join(folder, 'data'), c); E = E0[E0.unique_id.isin(N.states)].copy(); E['o'] = pd.PeriodIndex(E.origin, freq='M'); E['h'] = E.h.astype(int); E['model'] = 'ens'; t = [o + h for o, h in zip(E.o, E.h)]; at = N.actual
        E['y'] = [np.log(at[u, b] / at[u, a]) if (u, b) in at else np.nan for u, a, b in zip(E.unique_id, E.o, t)]; E['masked'] = [(u, a) in N.gap or (u, b) in N.gap for u, a, b in zip(E.unique_id, E.o, t)]
        Q = UT.advice_quantiles(E[['model', 'unique_id', 'o', 'h'] + UT.QC + ['y', 'masked']].reset_index(drop=True), N); F = {w: UT.by_case(Q[w]) for w in ('raw', 'recal', 'pr36')}
        for u, s in sorted(F['raw']):
            R, b = N.ratios(u, s), N.reference(u, s); T = {w: F[w].get((u, s), {}) for w in F}
            if R is None or b is None or any(len(T[w].get(m, [])) < 13 - m for w in F for m in range(5, 13)):
                continue
            z = {w: {k: T[w][5 + k][: 8 - k] for k in range(8)} for w in F}
            case = (c, u, s, R, N.r[u, s], UT.LAM, b, {w: {k: np.exp(DV.to100(z[w][k])) for k in z[w]} for w in ('recal', 'pr36')}, {k: np.exp(z['raw'][k][:, 9:10]) for k in z['raw']}); cases.append(case)
            may = [pd.Period(f'{y}-05', 'M') for y in range(s - 3, s)]; other.append((*case[:6], float(np.mean([N.price[u, x] for x in may])) / N.price[u, pd.Period(f'{s}-05', 'M')], *case[7:]))
        print(c, 'ready', flush=True)
    X = sales(cases); far = None
    if which == 'first':
        W = pd.read_csv(os.path.join(folder, 'results', 'us_rows.csv.gz')); W = W[(W.forecaster == 'ens') & (W.rule == 'SF')]; at = pd.MultiIndex.from_frame(X[['place', 'season']])
        v = lambda w, f: W[(W.way == w) & (W.variant == f)].set_index(['unique_id', 'season']).V.reindex(at).to_numpy()
        far = {n: float(np.abs(v(w, f) - X['V ' + n].to_numpy()).max()) for n, w, f in (('M', 'median', 'base'), ('D own', 'recal', 'base'), ('D shared', 'recal', 'common fallback'), ('R own', 'pr36', 'base'), ('R shared', 'pr36', 'common fallback'))}
    some = ['M', 'D own', 'D shared', 'A', 'B']; more = {'reference from three years': sales(other, ways=some), 'reference 10 percent higher': sales(cases, scale=1.1, ways=some), 'reference 10 percent lower': sales(cases, scale=0.9, ways=some),
                                                         'limit of 5 percent': sales(cases, alpha=0.05, ways=some), 'limit of 20 percent': sales(cases, alpha=0.20, ways=some), **{f'only {c}': X[X.group == c] for c in C.CROPS}}
    return X, far, {k: {'levels': {w: {n: float(yearly(Y, w, n).mean()) for n in MEASURES} for w in some}, 'comparisons': compare(Y, MAIN, True), 'sales': len(Y)} for k, Y in more.items()}


def part(name, out):
    X, far, more = pakistan() if name == 'pakistan' else states(name)
    if far is not None:
        assert max(far.values()) < 2e-8, far                                              # the sales of the paper come out again
    J = {'sales': len(X), 'harvests': int(X.season.nunique()), 'levels': levels(X), 'comparisons': compare(X, PAIRS, name != 'pakistan'), 'largest difference from the stored sales of the paper': far}
    if more:
        J['other settings'] = more
    json.dump(J, open(out + '.json', 'w')); X.to_csv(out + '.csv', index=False, float_format='%.10f')


def main():
    from paths import RESULTS
    J, kept = {'defined in': 'docs/analysis_spec_v1.38.md', 'note': 'exploratory; the four new crops were not part of the registered second test for this rule'}, []
    with tempfile.TemporaryDirectory(prefix='simple_rules_') as top:
        for label, name in PARTS.items():
            subprocess.run([sys.executable, os.path.abspath(__file__), name, os.path.join(top, name)], check=True); J[label] = json.load(open(os.path.join(top, name + '.json'))); kept.append(pd.read_csv(os.path.join(top, name + '.csv')).assign(data=label))
    json.dump(J, open(RESULTS + 'simple_rules.json', 'w'), indent=1); pd.concat(kept).round(8).to_csv(RESULTS + 'simple_rules_sales.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    tell = lambda o: f"{o['mean']:+.2f} ({o.get('wide90', o['ci90'])[0]:+.2f} to {o.get('wide90', o['ci90'])[1]:+.2f}) {o['positive']}/{o['negative']}/{o['zero']}"
    for label in PARTS:
        P = J[label]; print(f"\n{label}: {P['sales']} sales, {P['harvests']} harvests")
        for w in WAYS:
            o = P['levels'][w]; print(f"  {w:9s} below {o['below']:6.2f} percent ({o['sales below the reference']})   shortfall {o['shortfall']:6.2f}   revenue {o['revenue']:+6.2f}")
        for k, o in P['comparisons'].items():
            print(f"  {k:16s} below {tell(o['below'])}   shortfall {tell(o['shortfall'])}   revenue {tell(o['revenue'])}   another month {o['another month, percent of sales']:.0f}")
        for k, o in P.get('other settings', {}).items():
            print(f"  {k}: " + ';  '.join(f"{p} below {tell(c['below'])}, revenue {tell(c['revenue'])}" for p, c in o['comparisons'].items()))


if __name__ == '__main__':
    part(*sys.argv[1:]) if len(sys.argv) > 1 else main()
