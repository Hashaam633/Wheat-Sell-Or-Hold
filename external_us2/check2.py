"""
The two registered steps, the six other tests, the three comparisons without a test and the harvest of 2008 computed a second time, by a program that shares no code with second_test.py and the programs
it uses. It was written before any price of the new crops was opened. It reads the four Quick Stats exports, FEDFUNDS, the rule that panel2.py wrote down (which it checks), the forecasts of the seven models or their stored average, and first_years.csv, and
goes from there to the states that enter, the average forecast, the recalibration factors, the past errors, the usual size of the risk, every sale, the yearly numbers and the two intervals. Every sale value must agree
with results/second_test_sales.csv.gz and every mean with results/second_test.json. The intervals use other random draws, so their ends may differ by the random error of the draws.
From settings.py it takes only the names of the data items and the harvest months. Months are whole numbers (12 x year + month - 1).
Usage: python external_us2/check2.py [data folder]      Output: results/check2.json
"""
import csv
import gzip
import json
import lzma
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from settings import HARVEST_END, ITEMS  # noqa: E402

MON = {m: i for i, m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}; START, END = 12 * 1977, 12 * 2026 + 7
NORMAL = statistics.NormalDist(); LEVELS = [(2 * i + 1) / 200 for i in range(100)]; Z100 = np.array([NORMAL.inv_cdf(p) for p in LEVELS]); SD100 = float(np.std(Z100)); TOP = NORMAL.inv_cdf(0.995); Z35 = [NORMAL.inv_cdf((2 * i + 1) / 70) for i in range(35)]
A35, B35 = np.repeat(Z35, 35), np.tile(Z35, 35); TENTHS = [i / 10 for i in range(11)]; LOSS = COST = 0.003


def opened(path):
    return gzip.open(path, 'rt', newline='') if path.endswith('.gz') else lzma.open(path, 'rt', newline='') if path.endswith('.xz') else open(path, newline='')


def number(m):
    return 12 * int(m[:4]) + int(m[5:7]) - 1


def u4(v):
    return (np.maximum(v, 1e-6) ** -3.0 - 1) / -3.0


def stretch(q, p):
    """Quantile at the level p (between 0 and 1) from nineteen quantiles, by straight lines that go on beyond the outermost two."""
    x = p * 20 - 1; i = min(max(int(math.floor(x)), 0), 17); return q[i] + (x - i) * (q[i + 1] - q[i])


class Crop:
    def __init__(self, name, folder, res, share, run):
        self.name, seen = name, {}
        with open(os.path.join(folder, f'nass_prices_received_{name}.csv'), newline='') as f:
            for r in csv.DictReader(f):
                if r['Program'] == 'SURVEY' and r['Geo Level'] == 'STATE' and r['Data Item'] == ITEMS[name] and r['Period'] in MON:
                    try:
                        seen[r['State'], 12 * int(r['Year']) + MON[r['Period']]] = float(r['Value'].replace(',', ''))
                    except ValueError:
                        pass                                                        # (D), (S), (NA)
        self.price, self.gap, self.first = {}, set(), {}
        for state in sorted({s for s, _ in seen}):
            have = [(state, t) in seen for t in range(START, END + 1)]; longest = max(map(len, ''.join('x' if a else '.' for a in have).split('x')))
            if state in HARVEST_END[name] and sum(have) >= share * len(have) and longest <= run:
                u, last = f"{name}_{state.lower().replace(' ', '_')}", None; self.first[u] = HARVEST_END[name][state] - 1
                for t, a in zip(range(START, END + 1), have):
                    last = seen[state, t] if a else last
                    if last is not None:
                        self.price[u, t] = last
                        if not a:
                            self.gap.add((u, t))
        self.states = sorted(self.first); self.read(res)

    def read(self, res):
        path = os.path.join(res, f'us_forecasts_{self.name}.csv.gz'); self.Q = {}
        if os.path.exists(path):
            tot, seen = {}, {}
            with opened(path) as f:
                for r in csv.DictReader(f):
                    k = (r['unique_id'], number(r['origin']), int(r['h'])); q = np.sort([float(r[f'q{5 * i / 100:.2f}']) for i in range(1, 20)]); tot[k] = tot.get(k, 0) + q; seen.setdefault(k, set()).add(r['model'])
            self.Q = {k: q / 7 for k, q in tot.items() if len(seen[k]) == 7}; self.source = 'forecasts of the seven models'
        else:
            with opened(os.path.join(res, 'ensemble.csv.xz')) as f:
                for r in csv.reader(f):
                    if r[0].startswith(self.name + '_') and r[0] in self.first:
                        self.Q[r[0], number(r[1]), int(r[2])] = np.array([float(x) for x in r[3:]])
            self.source = 'stored average of the seven models'
        self.factor = {}; self.err = {h: ([], []) for h in range(1, 13)}
        for u in self.states:
            log_w, issued = 0.0, {}
            for o in sorted({k[1] for k in self.Q if k[0] == u}):
                miss = [not issued[o - h, h][0] <= self.change(u, o - h, h) <= issued[o - h, h][1] for h in range(1, 13) if (o - h, h) in issued and self.change(u, o - h, h) is not None]
                log_w += 0.1 * (sum(miss) / len(miss) - 0.2) if miss else 0.0
                for h in range(1, 13):
                    q = self.Q.get((u, o, h))
                    if q is not None:
                        w = self.factor[u, o, h] = math.exp(log_w); issued[o, h] = (q[9] + w * (q[1] - q[9]), q[9] + w * (q[17] - q[9]))
        for (u, o, h), q in self.Q.items():
            y = self.change(u, o, h)
            if y is not None:
                self.err[h][0].append(o); self.err[h][1].append(y - q[9])
        self.err = {h: (np.array(a), np.array(e)) for h, (a, e) in self.err.items()}; self.memo, self.known = {}, {}

    def change(self, u, o, h):
        return None if (u, o) in self.gap or (u, o + h) in self.gap or (u, o + h) not in self.price or (u, o) not in self.price else math.log(self.price[u, o + h] / self.price[u, o])

    def error_sd(self, o, h):
        if (o, h) not in self.memo:
            a, e = self.err[h]; x = e[(a + h <= o) & (a >= o - 35)]; self.memo[o, h] = math.sqrt(((x - x.mean()) ** 2).sum() / (len(x) - 1))
        return self.memo[o, h]

    def law(self, who, u, o, h, z):
        """Log price change h months ahead, as farmer D, N (or O), Z or Y sees it, at the standard normal numbers z. Y comes as a pair with his standard deviation."""
        q = np.sort(self.Q[u, o, h]); w = self.factor[u, o, h]; r = q[9] + w * (q - q[9])
        if who == 'D':
            return np.array([stretch(r, NORMAL.cdf(x)) for x in np.atleast_1d(z)])
        if who == 'Z':
            return q[9] + self.error_sd(o, h) * z
        if isinstance(who, tuple) and who[0] == 'Y':
            return q[9] + who[1][o, h] * z
        return q[9] + (who[1] if isinstance(who, tuple) else 1) * self.size(u, o, h) * z

    def size(self, u, o, h):
        """Standard deviation of the recalibrated distribution, from a hundred equally likely levels."""
        if (u, o, h) not in self.known:
            q = np.sort(self.Q[u, o, h]); w = self.factor[u, o, h]; r = q[9] + w * (q - q[9]); self.known[u, o, h] = float(np.std([stretch(r, p) for p in LEVELS])) / SD100
        return self.known[u, o, h]

    def usual(self, cases, early):
        """The usual size of farmer Y for every case: root of the mean variance, over the cases of all earlier harvests of the crop, of the forecasts for the same pair of months (first harvest: its own mean)."""
        e = 1 if early else 0; pairs = [(k - e, j - k + e) for k in range(8) for j in range(k if early else k + 1, 9)]; by = {}
        for u, y, t in cases:
            by.setdefault(y, []).append([self.size(u, t + a, h) ** 2 for a, h in pairs])
        out = {}
        for y in by:
            v = [x for z in by for x in by[z] if z < y] or by[y]; m = [math.sqrt(statistics.fmean(x[i] for x in v)) for i in range(len(pairs))]; out[y] = dict(zip(pairs, m))
        return {(u, y): {(t + a, h): v for (a, h), v in out[y].items()} for u, y, t in cases}

    def cases(self):
        out = []
        for u in self.states:
            for y in range(1984, 2026):
                t = 12 * y + self.first[u]
                if all((u, t + k) in self.price and (u, t + k) not in self.gap for k in range(-1, 9)) and all((u, t + k, h) in self.Q for k in range(-1, 8) for h in range(1, 9 - k)):
                    out.append((u, y, t))
        return out


def net(ratio, k, r):
    return (ratio * (1 - LOSS) ** k - COST * k) / (1 + r) ** (k / 12)


def one_sale(C, u, t, r, early):
    """The median's advice for the whole crop: the value of the sale."""
    R = [C.price[u, t + k] / C.price[u, t] for k in range(9)]; med = lambda o, h: math.exp(C.Q[u, o, h][9])
    for k in range(8):
        if early:
            base = C.price[u, t + k - 1] / C.price[u, t] if k else 1.0; x = [base * med(t + k - 1, j - k + 1) for j in range(k, 9)]; fee = x[0] if k == 0 else 1.0       # in the first decision the storage cost is a share of the expected harvest price
            v = [(x[j - k] * (1 - LOSS) ** j - COST * j * fee) / (1 + r) ** (j / 12) for j in range(k, 9)]
        else:
            v = [net(R[k], k, r)] + [net(R[k] * med(t + k, j - k), j, r) for j in range(k + 1, 9)]
        if v[0] >= max(v[1:]):
            return net(R[k], k, r)
    return net(R[8], 8, r)


def in_parts(C, who, u, t, r, early, shares=TENTHS):
    """Every month the share of the remaining grain (in tenths) with the highest expected utility, one later month for the rest; the larger share on a tie. With the shares 0 and 1 the crop is sold at once."""
    R = [C.price[u, t + k] / C.price[u, t] for k in range(9)]; bank, left = 0.0, 1.0
    for k in range(8):
        if early:
            base = C.price[u, t + k - 1] / C.price[u, t] if k else 1.0; g = lambda j: base * np.exp(C.law(who, u, t + k - 1, j - k + 1, zed[j])); zed = {}
            for j in range(k, 9):
                h = j - k + 1; c = h ** -0.5; zed[j] = np.clip(c * A35 + math.sqrt(1 - c * c) * B35, -TOP, TOP)
            now = g(k); fee = now if k == 0 else 1.0; val = lambda x, j: (x * (1 - LOSS) ** j - COST * j * fee) / (1 + r) ** (j / 12); now, later = val(now, k), [val(g(j), j) for j in range(k + 1, 9)]
        else:
            now, later = net(R[k], k, r), [net(R[k] * np.exp(C.law(who, u, t + k, j - k, Z100)), j, r) for j in range(k + 1, 9)]
        best, share = -math.inf, 1.0
        for s in reversed(shares):
            e = max(float(np.mean(u4(bank + left * (s * now + (1 - s) * x)))) for x in later)
            if e > best + 1e-12:
                best, share = e, s
        bank += left * share * net(R[k], k, r); left = left * (1 - share)
        if left < 1e-9:
            return bank
    return bank + left * net(R[8], 8, r)


def yearly(cells, value):
    """Mean utility of each harvest: the states of a crop, then the crops that have a state in this harvest."""
    by = {}
    for (c, u, y), v in zip(cells, value):
        by.setdefault(y, {}).setdefault(c, []).append(float(u4(v)))
    return np.array([statistics.fmean(statistics.fmean(x) for x in by[y].values()) for y in sorted(by)]), sorted(by)


def sure(U):
    m = float(U.mean()); c = (1 - 3 * m) ** (-1 / 3); return 100 * (c + c ** 4 * (U - m))


def both(x, seed=7, draws=200000):
    """The combined 90 percent interval: sign-flip test inverted by search, studentized bootstrap; and the larger p-value for a mean above d."""
    rng = np.random.default_rng(seed); n = len(x); S = rng.integers(0, 2, (draws, n), dtype=np.int8) * 2.0 - 1; b = x[rng.integers(0, n, (draws, n))]; t = (b.mean(1) - x.mean()) / (b.std(1, ddof=1) / n ** 0.5); se = x.std(ddof=1) / n ** 0.5
    above = lambda z, d: (1 + ((S @ (z - d)) >= (z - d).sum() - 1e-9).sum()) / (1 + draws)

    def end(z):                                                                     # the largest d with p(mean > d) at most 5 percent
        lo, hi = z.mean() - 6 * se, z.mean()
        for _ in range(26):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if above(z, mid) <= 0.05 else (lo, mid)
        return lo
    q = np.quantile(t, (0.05, 0.95)); lo, hi = min(end(x), x.mean() - q[1] * se), max(-end(-x), x.mean() - q[0] * se)
    return [lo, hi], lambda d: max(above(x, d), (1 + (t >= (x.mean() - d) / se).sum()) / (1 + draws)), lambda d: max(above(-x, -d), (1 + (-t >= (d - x.mean()) / se).sum()) / (1 + draws))


def main(folder=None):
    folder = folder or os.path.join(HERE, 'data'); res = os.path.join(os.path.dirname(folder), 'results') if os.path.basename(folder) == 'data' else folder; rule = json.load(open(os.path.join(folder, 'panel_rule.json')))
    with open(os.path.join(folder, 'fedfunds.csv'), newline='') as f:
        rate = {number(a): float(b) / 100 + 0.05 for a, b in list(csv.reader(f))[1:]}
    for share, run in ((0.95, 3), (0.90, 6)):                                       # the rule for the states and crops, once more
        crops = {c: Crop(c, folder, res, share, run) for c in ITEMS}; keep = [c for c in ITEMS if len(crops[c].states) >= 3]
        if len(keep) >= 3:
            break
    assert keep == rule['crops that enter'] and share == rule['share of months'] and run == rule['longest run of missing months'], (keep, share, run, rule)
    ways = {'V M': 'M', 'V O': 'O', 'V N': 'N', 'V D': 'D', 'V Z': 'Z', 'V Y': 'Y', 'V N x 0.5': ('N', 0.5), 'V N x 2': ('N', 2)}; cells, V = [], {}
    for c in keep:
        cases = crops[c].cases(); usual = {early: crops[c].usual(cases, early) for early in (False, True)}
        for u, y, t in cases:
            cells.append((c, u, y)); r = rate[t]
            for early in (False, True):
                for col, who in ways.items():
                    if not early or ' x ' not in col:
                        v = one_sale(crops[c], u, t, r, early) if who == 'M' else in_parts(crops[c], 'N', u, t, r, early, (0.0, 1.0)) if who == 'O' else in_parts(crops[c], ('Y', usual[early][u, y]) if who == 'Y' else who, u, t, r, early)
                        V.setdefault(col + (', a month earlier' if early else ''), []).append(v)
        print(c, len(crops[c].states), 'states ready', flush=True)
    for tag in ('', ', a month earlier'):
        V['V H' + tag] = [0.5 + 0.5 * v for v in V['V M' + tag]]
    with opened(os.path.join(res, 'second_test_sales.csv.gz')) as f:
        rows = {(r['group'], r['place'], int(r['season'])): r for r in csv.DictReader(f)}
    assert set(rows) == set(cells) and len(rows) == len(cells); bad = [(k, col) for col in V for k, v in zip(cells, V[col]) if abs(v - float(rows[k][col])) > 1.5e-8 * 10]; n = sum(map(len, V.values()))
    Y = lambda a, b, tag='', only=None: (lambda i: sure(yearly([cells[j] for j in i], [V[f'V {a}{tag}'][j] for j in i])[0]) - sure(yearly([cells[j] for j in i], [V[f'V {b}{tag}'][j] for j in i])[0]))([j for j, c in enumerate(cells) if only is None or c[0] in only])
    old = {int(r['harvest']): float(r['N - H']) for r in csv.DictReader(open(os.path.join(HERE, 'first_years.csv'), newline=''))}; o = np.array([old[y] for y in yearly(cells, V['V M'])[1]]); x = Y('N', 'H'); s = float((x * o).sum() / (o * o).sum())
    D = {'step 1, N - H: by the size of the risk, over half at harvest': x, 'step 2, D - N: shape of the distribution': Y('D', 'N'), 'T1': Y('N', 'H', ', a month earlier'), 'T2': Y('Z', 'H'), 'T3': Y('D', 'M'), 'T4': Y('N', 'N x 0.5'), 'T6': x - s * o, 'N - Y': Y('N', 'Y'), 'O - H': Y('O', 'H'), 'O - D': Y('O', 'D')}
    if {'barley', 'oats'} & set(keep):
        D['T5'] = Y('N', 'H', '', ('barley', 'oats'))
    J = json.load(open(os.path.join(res, 'second_test.json')))['registered']; stored = {**{k: J[k] for k in list(D)[:2]}, **{k[:2]: v for k, v in J['other tests'].items()}, **{k[:5]: v for k, v in J['fixed in advance, without a test'].items()}}; out = {}
    for k, d in D.items():
        ends, up, down = both(d); w = stored[k]; out[k] = {'mean': float(d.mean()), 'interval': [float(e) for e in ends], 'p above zero': float(up(0.0)), 'same mean': bool(abs(d.mean() - w['mean']) < 1e-6), 'ends differ by': float(max(abs(a - b) for a, b in zip(ends, w['wide90']))), 'half width': float(w['wide90'][1] - w['wide90'][0]) / 2}
        if k.startswith('step 2'):
            out[k]['p within 0.25'] = float(max(up(-0.25), down(0.25)))
    (l1, h1), (l2, h2) = (out[k]['interval'] for k in list(D)[:2]); reading = (1 if l2 > -0.25 and h2 < 0.25 else 2) if l1 > 0 else 4 if h1 < 0 else 3
    at = yearly(cells, V['V M'])[1].index(2008); alone = J['the harvest of 2008']; far = 0.0; signs = True         # the harvest of 2008 on its own: every number and every sign for both times of decision
    for time, tag in (('in the month of the sale', ''), ('a month before the sale', ', a month earlier')):
        z = {k: float(Y(k[0], k[-1], tag)[at]) for k in alone[time]['all crops']}; far = max(far, *(abs(v - alone[time]['all crops'][k]) for k, v in z.items())); signs &= alone[time]['sign as expected'] == {k: z[k] > 0 if k == 'N - H' else z[k] < 0 for k in ('N - H', 'O - H', 'Z - H', 'Y - H')}
        far = max(far, *(abs(float(Y(k[0], k[-1], tag, (c,))[yearly([x for x in cells if x[0] == c], [1.0] * sum(x[0] == c for x in cells))[1].index(2008)]) - v) for c, q in alone[time]['each crop'].items() for k, v in q.items()))
    fine = bool(not bad and far < 1e-6 and signs and set(stored) == set(D) and all(v['same mean'] and v['ends differ by'] < 0.06 * v['half width'] + 1e-6 for v in out.values()) and reading == J['reading']['case'])
    json.dump({'source': crops[keep[0]].source, 'state-seasons': len(cells), 'sales compared': n, 'sales with another value': len(bad), 'examples': [str(b) for b in bad[:5]], 'comparisons': out, 'harvest of 2008, largest difference': far, 'harvest of 2008, same signs': bool(signs), 'reading': reading, 'everything agrees': fine}, open(os.path.join(res, 'check2.json'), 'w'), indent=1)
    print(f'{n:,} sale values compared, {len(bad)} differ', bad[:3]); [print(f"  {k}: {v['mean']:+.3f} ({v['interval'][0]:+.3f} to {v['interval'][1]:+.3f}), same mean: {v['same mean']}, ends differ by at most {v['ends differ by']:.4f}") for k, v in out.items()]
    print(f'  the harvest of 2008: largest difference {far:.1e}, same signs: {bool(signs)}'); print('reading: case', reading, '| everything agrees' if fine else '| SOMETHING DIFFERS'); return 0 if fine else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
