"""
Added in v1.38: the sales of code/simple_rules.py found a second time. This program shares no code with simple_rules.py and the programs it uses. Prices, average forecasts, recalibration factors and medians come from the second programs
of the paper (code/second_chain.py for Pakistan, external_us/check_us.py and external_us2/check2.py for the two sets of U.S. crops); the decisions, the averages and the intervals of the two main comparisons are written anew here.
Every sale month and value must equal the stored one (results/simple_rules_sales.csv.gz), and every average that of results/simple_rules.json; the script stops if one does not. The intervals use other random draws.
Output: results/simple_rules_check.json
"""
import csv
import gzip
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); RES = os.path.join(ROOT, 'results')
sys.path[:0] = [os.path.join(ROOT, 'external_us'), os.path.join(ROOT, 'external_us2')]
import check2 as C2  # noqa: E402
import check_us as C1  # noqa: E402
import second_chain as PK  # noqa: E402

LAST = 8


def worth(price, k, r):
    """A sale k months after the harvest month, in units of the harvest price: 0.3 percent lost and 0.3 percent of storage cost a month, interest."""
    return (price * 0.997 ** k - 0.003 * k) * (1 + r) ** (-k / 12)


def by_distribution(p, r, b, draws, mid, shared):
    """Month of sale of the farmer who sells in the best month among those with a chance of at most 10 percent of falling below b."""
    for k in range(LAST):
        now = worth(p[k], k, r); chance, mean, plain = [float(now < b)], [now], [now]
        for j in range(k + 1, LAST + 1):
            v = np.maximum(worth(p[k] * draws(k, j), j, r), 1e-6); chance.append(float((v < b).mean())); mean.append(float(v.mean())); plain.append(worth(p[k] * mid(k, j), j, r))
        fine = [i for i, c in enumerate(chance) if c < 0.1 + 1e-9]
        if fine:
            score = {i: mean[i] for i in fine}
        elif shared:
            score = dict(enumerate(plain))
        else:
            score = {i: mean[i] for i, c in enumerate(chance) if c < min(chance) + 1e-9}
        if 0 in score and score[0] >= max(score.values()):
            return k
    return LAST


def by_target(p, r, b, mid=None, band=math.inf, last=LAST):
    """Month of sale of the farmer who sells once the value lies in [b, (1 + band) b), and otherwise follows the median (mid) or waits."""
    for k in range(last):
        now = worth(p[k], k, r)
        if b <= now < (1 + band) * b or mid is not None and all(now >= worth(p[k] * mid(k, j), j, r) for j in range(k + 1, LAST + 1)):
            return k
    return last


def cases():
    """(data, group, place, harvest, nine prices, rate, reference, draws, median)"""
    for m in PK.MARKETS:
        for s in range(2013, 2026):
            t = PK.month(f'{s}-05')
            if (m, t, 8) in PK.Q:
                p0 = PK.price[m, t]
                yield 'Pakistan', 'wheat', 'wfp_wheat_' + m, s, [PK.price[m, t + k] / p0 for k in range(9)], PK.policy[t] + 0.05, PK.cost[s] / p0, lambda k, j, m=m, t=t: PK.ratios('recal', m, t + k, j - k), lambda k, j, m=m, t=t: math.exp(PK.Q[m, t + k, j - k][9])
    for name in C1.ITEM:
        C = C1.Crop(name)
        for u, s in C.cells()[0]:
            b = C.reference(u, s); t = 12 * s + C.harvest[u] - 1
            if b is not None:
                yield 'first three crops', name, u, s, [C.price[u, t + k] / C.price[u, t] for k in range(9)], C1.RATE[t], b, lambda k, j, C=C, u=u, t=t: C.ratios('recal', u, t + k, j - k), lambda k, j, C=C, u=u, t=t: math.exp(C.Q[u, t + k, j - k][9])
    folder = os.path.join(ROOT, 'external_us2')
    for name in C2.ITEMS:
        C = C2.Crop(name, os.path.join(folder, 'data'), os.path.join(folder, 'results'), 0.95, 3); level = [(i + 0.5) / 100 for i in range(100)]

        def draws(u, o, h, C=C):
            q = C.Q[u, o, h]; z = np.sort(q[9] + C.factor[u, o, h] * (q - q[9])); return np.exp([C2.stretch(z, x) for x in level])
        for u in C.states:
            for s in range(1984, 2026):
                t = 12 * s + C.first[u]; old = [t - 12 * i for i in range(1, 6)]
                if any((u, x) in C.gap or (u, x) not in C.price for x in [*old, *range(t, t + 9)]) or any((u, t + k, j - k) not in C.Q for k in range(8) for j in range(k + 1, 9)):
                    continue
                p0 = C.price[u, t]
                yield 'four new crops', name, u, s, [C.price[u, t + k] / p0 for k in range(9)], C1.RATE[t], sum(C.price[u, x] for x in old) / 5 / p0, lambda k, j, u=u, t=t, f=draws: f(u, t + k, j - k), lambda k, j, C=C, u=u, t=t: math.exp(C.Q[u, t + k, j - k][9])


def main():
    stored = {(r['data'], r['place'], int(r['season'])): r for r in csv.DictReader(gzip.open(os.path.join(RES, 'simple_rules_sales.csv.gz'), 'rt', newline=''))}; J = json.load(open(os.path.join(RES, 'simple_rules.json')))
    cell, n, far, seen, other = {}, 0, 0.0, set(), []
    for data, group, place, s, p, r, b, draws, mid in cases():
        month = {'M': by_target(p, r, b, mid, band=0), 'D own': by_distribution(p, r, b, draws, mid, False), 'D shared': by_distribution(p, r, b, draws, mid, True), 'A': by_target(p, r, b, mid), 'B': by_target(p, r, b),
                 **{f'A {x}': by_target(p, r, b, mid, band=x / 100) for x in (10, 20, 30)}, **{f'B {x}': by_target(p, r, b, last=x) for x in (2, 4)}, 'harvest': 0}
        row = stored[data, place, s]; seen.add((data, place, s)); far = max(far, abs(float(row['b']) - b))
        for w, k in month.items():
            v = worth(p[k], k, r); n += 1
            if k != int(row['k ' + w]):
                other.append([data, place, s, w, int(row['k ' + w]), k])
            else:
                far = max(far, abs(float(row['V ' + w]) - v))
            for name, x in (('below', 100.0 * (v < b - 1e-12)), ('shortfall', 100 * max(b - v, 0.0)), ('revenue', 100 * (v - 1))):
                cell.setdefault((data, w, name), {}).setdefault(s, {}).setdefault(group, []).append(x)
    assert seen == set(stored), len(set(stored) - seen)
    year = {k: {s: np.mean([np.mean(x) for x in g.values()]) for s, g in d.items()} for k, d in cell.items()}; gap = max(abs(np.mean(list(y.values())) - J[d]['levels'][w][m]) for (d, w, m), y in year.items())
    rng, ends = np.random.default_rng(38), {}
    for data in ('first three crops', 'four new crops'):
        for a, b in (('D shared', 'A'), ('D own', 'B')):
            for m in ('below', 'revenue'):
                x = np.array([year[data, a, m][s] - year[data, b, m][s] for s in sorted(year[data, a, m])]); c = len(x); flip = (rng.integers(0, 2, (100000, c)) * 2 - 1.0)
                shift = lambda z: max(d for d in np.linspace(z.mean() - 8 * z.std() / c ** 0.5, z.mean(), 1601) if (flip @ (z - d) >= (z - d).sum() - 1e-9).mean() <= 0.05)          # largest d that the sign-flip test rejects at 5 percent
                i = rng.integers(0, c, (50000, c)); y = x[i]; se = y.std(1, ddof=1) / c ** 0.5; t = np.divide(y.mean(1) - x.mean(), se, out=np.zeros(len(y)), where=se > 1e-12); own = x.std(ddof=1) / c ** 0.5
                lo, hi = min(shift(x), x.mean() - np.quantile(t, 0.95) * own), max(-shift(-x), x.mean() - np.quantile(t, 0.05) * own); was = J[data]['comparisons'][f'{a} - {b}'][m]['wide90']; ends[f'{data}, {a} - {b}, {m}'] = {'here': [float(lo), float(hi)], 'stored': was}
    print(f'{n} sales compared, {len(other)} in another month, largest difference in value {far:.1e}, in an average {gap:.1e}', other[:5])
    for k, o in ends.items():
        print(f"  {k}: {o['here'][0]:+.2f} to {o['here'][1]:+.2f}, stored {o['stored'][0]:+.2f} to {o['stored'][1]:+.2f}")
    assert not other and far < 2e-7 and gap < 1e-6, 'the two programs do not agree'
    json.dump({'sales compared': n, 'sales in another month': len(other), 'largest difference in value': far, 'largest difference in an average': gap, 'combined 90 percent intervals with other random draws': ends}, open(os.path.join(RES, 'simple_rules_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
