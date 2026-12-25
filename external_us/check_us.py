"""
The U.S. test computed a second time by a program that shares no code with the registered one (us_panel.py, us_test.py and the scripts
of code/ that they use). It is not one of the 21 registered files: it was written on December 25, 2026, while the registered program was
still computing its forecasts, so before any result was known. It changes nothing. It reads

  the three Quick Stats exports and FEDFUNDS (data/), the forecasts of the seven models (results/us_forecasts_*.csv.gz)

and goes from there to the panel of eligible states, the ensemble, the recalibration factor of each state, the errors of past forecasts
pooled over the states of a crop, the sales under the monthly rule and the safety-first rule (both fallbacks), the yearly averages, the
two intervals and the row of the table in Section 6 of PROTOCOL.md. Every sale must have the same month and the same value as in
results/us_rows.csv.gz, and every mean the same value as in results/us_results.json. The two intervals use other random draws than the
registered program, so their ends may differ by the random error of the draws. From us_config.py it takes only the list of harvest months.
Months are whole numbers here (12 x year + month - 1), as in code/second_chain.py.
The forecasts of the single models (138 MB) are not kept in the repository; run_us.sh makes them again in two to three hours. Their
average, the ensemble, is kept (results/us_ensemble.csv.xz, written by this program with --store). If the forecasts are missing, this
program starts from the stored ensemble.
Usage: python external_us/check_us.py [--store]     Output: results/check_us.json
"""
import csv
import gzip
import json
import lzma
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DATA, RES = os.path.join(HERE, 'data'), os.path.join(HERE, 'results')
sys.path.insert(0, HERE)
from us_config import HARVEST_END  # noqa: E402

ITEM = {'wheat': 'WHEAT, WINTER - PRICE RECEIVED, MEASURED IN $ / BU', 'corn': 'CORN, GRAIN - PRICE RECEIVED, MEASURED IN $ / BU', 'soybeans': 'SOYBEANS - PRICE RECEIVED, MEASURED IN $ / BU'}
MON = {m: i for i, m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}
SEVEN = {'snaive', 'm0', 'sarima', 'ets', 'msar', 'lgbm', 'qrf'}
P19 = [round(0.05 * i, 2) for i in range(1, 20)]
START, END = 12 * 1977, 12 * 2026 + 7
YEARS = range(1984, 2026)
WAYS = ['median', 'raw', 'recal', 'pr', 'pr36']
ENSEMBLE = os.path.join(RES, 'us_ensemble.csv.xz')


def opened(path, mode='rt'):
    return gzip.open(path, mode, newline='') if path.endswith('.gz') else lzma.open(path, mode, newline='') if path.endswith('.xz') else open(path, newline='')


# ---- interest: federal funds rate of the harvest month plus five points
with opened(os.path.join(DATA, 'fedfunds.csv')) as f:
    RATE = {12 * int(a[:4]) + int(a[5:7]) - 1: float(b) / 100 + 0.05 for a, b in list(csv.reader(f))[1:]}


class Crop:
    def __init__(self, name):
        self.name = name; seen = {}
        with opened(os.path.join(DATA, f'nass_prices_received_{name}.csv')) as f:
            for r in csv.DictReader(f):
                if r['Program'] == 'SURVEY' and r['Geo Level'] == 'STATE' and r['Data Item'] == ITEM[name] and r['Period'] in MON:
                    try:
                        x = float(r['Value'].replace(',', ''))
                    except ValueError:                                   # (D), (S), (NA)
                        continue
                    seen[(r['State'], 12 * int(r['Year']) + MON[r['Period']])] = x
        self.price, self.gap, self.harvest = {}, set(), {}
        for state in sorted({k[0] for k in seen}):
            have = [(state, t) in seen for t in range(START, END + 1)]
            longest = max((len(z) for z in ''.join('x' if a else '.' for a in have).split('x')), default=0)
            if state in HARVEST_END[name] and sum(have) >= 0.95 * len(have) and longest <= 3:
                u = f"{name}_{state.lower().replace(' ', '_')}"; self.harvest[u] = HARVEST_END[name][state]; last = None
                for t, a in zip(range(START, END + 1), have):
                    if a:
                        last = seen[(state, t)]
                    elif last is not None:
                        self.gap.add((u, t))
                    if last is not None:
                        self.price[(u, t)] = last
        self.states = sorted(self.harvest)
        self.read_forecasts(); self.recalibrate(); self.collect_errors()

    def outcome(self, u, o, h):
        if (u, o + h) not in self.price or (u, o) in self.gap or (u, o + h) in self.gap:
            return None
        return math.log(self.price[(u, o + h)] / self.price[(u, o)])

    def read_forecasts(self):
        self.incomplete = 0
        if not os.path.exists(os.path.join(RES, f'us_forecasts_{self.name}.csv.gz')):
            with opened(ENSEMBLE) as f:
                self.Q = {(r[0], 12 * int(r[1][:4]) + int(r[1][5:7]) - 1, int(r[2])): np.array([float(x) for x in r[3:]]) for r in csv.reader(f) if r[0].startswith(self.name + '_')}
            return
        total, count = {}, {}
        with opened(os.path.join(RES, f'us_forecasts_{self.name}.csv.gz')) as f:
            g = csv.reader(f); head = next(g); c = {k: head.index(k) for k in ('model', 'unique_id', 'origin', 'h')}; q0 = head.index('q0.05')
            for r in g:
                assert r[c['model']] in SEVEN
                key = (r[c['unique_id']], 12 * int(r[c['origin']][:4]) + int(r[c['origin']][5:7]) - 1, int(r[c['h']]))
                q = sorted(map(float, r[q0:q0 + 19]))
                if key in total:
                    total[key] = [a + b for a, b in zip(total[key], q)]; count[key].add(r[c['model']])
                else:
                    total[key] = q; count[key] = {r[c['model']]}
        self.Q = {k: np.array(v) / 7 for k, v in total.items() if len(count[k]) == 7}
        self.incomplete = len(total) - len(self.Q)

    def recalibrate(self):
        """One factor for each state. When a month's prices are published, the 80 percent intervals that were issued for this month one to
        twelve months ago are judged; the factor grows if more than 20 percent of them missed and shrinks if fewer did."""
        self.factor = {}
        for u in self.states:
            log_w, issued = 0.0, {}
            for o in sorted({k[1] for k in self.Q if k[0] == u}):
                miss = []
                for h in range(1, 13):
                    if (o - h, h) in issued and (y := self.outcome(u, o - h, h)) is not None:
                        lo, hi = issued[(o - h, h)]; miss.append(float(y < lo or y > hi))
                if miss:
                    log_w += 0.1 * (sum(miss) / len(miss) - 0.2)
                w = math.exp(log_w)
                for h in range(1, 13):
                    q = self.Q.get((u, o, h))
                    if q is not None:
                        self.factor[(u, o, h)] = w; issued[(o, h)] = (q[9] + w * (q[1] - q[9]), q[9] + w * (q[17] - q[9]))

    def collect_errors(self):
        self.err = {}
        for h in range(1, 13):
            z = [(o, y - q[9]) for (u, o, h_), q in self.Q.items() if h_ == h and (y := self.outcome(u, o, h)) is not None]
            self.err[h] = (np.array([a for a, _ in z]), np.array([b for _, b in z]))
        self.memo = {}

    def spread(self, o, h, window):
        if (o, h, window) not in self.memo:
            a, e = self.err[h]; e = np.sort(e[(a + h <= o) & ((a > o - window) if window else True)]); n = len(e)
            pos = [p * (n - 1) for p in P19]; i = [min(int(math.floor(x)), n - 2) for x in pos]
            self.memo[(o, h, window)] = np.array([e[k] + (x - k) * (e[k + 1] - e[k]) for x, k in zip(pos, i)]) - (e[(n - 1) // 2] + e[n // 2]) / 2
        return self.memo[(o, h, window)]

    def ratios(self, way, u, o, h):
        q = self.Q[(u, o, h)]; med = q[9]
        if way == 'median':
            return np.array([math.exp(med)])
        z = q if way == 'raw' else med + self.factor[(u, o, h)] * (q - med) if way == 'recal' else med + self.spread(o, h, {'pr': None, 'pr36': 36}[way])
        return np.exp(LINES @ np.sort(z))

    def cells(self):
        """State-seasons whose nine sale months have a published price and for which every forecast exists."""
        out, left = [], []
        for u in self.states:
            for s in YEARS:
                t0 = 12 * s + self.harvest[u] - 1
                if any((u, t0 + k) in self.gap or (u, t0 + k) not in self.price for k in range(9)):
                    left.append((u, s, 'price'))
                elif any((u, t0 + k, h) not in self.Q for k in range(8) for h in range(1, 9 - k)):
                    left.append((u, s, 'forecast'))
                else:
                    out.append((u, s))
        return out, left

    def reference(self, u, s):
        t = [12 * y + self.harvest[u] - 1 for y in range(s - 5, s)]
        return None if any((u, x) in self.gap or (u, x) not in self.price for x in t) else sum(self.price[(u, x)] for x in t) / 5 / self.price[(u, 12 * s + self.harvest[u] - 1)]


def hundred_lines():
    """Matrix that turns 19 quantiles into 100 levels (0.005 ... 0.995): straight lines between them and beyond the outermost two."""
    M = np.zeros((100, 19))
    for i in range(100):
        p = (i + 0.5) / 100; j = 0 if p < 0.05 else 17 if p > 0.95 else min(int((p - 0.05) / 0.05 + 1e-9), 17); a = (p - P19[j]) / 0.05
        M[i, j] += 1 - a; M[i, j + 1] += a
    return M


LINES = hundred_lines()


def net(R, k, r):
    return (R * 0.997 ** k - 0.003 * k) / (1 + r) ** (k / 12)


def monthly(C, way, u, s):
    t0 = 12 * s + C.harvest[u] - 1; r = RATE[t0]; p0 = C.price[(u, t0)]
    for k in range(8):
        now = C.price[(u, t0 + k)] / p0
        waiting = min(float(np.mean(1 / np.maximum(net(now * C.ratios(way, u, t0 + k, j - k), j, r), 1e-6))) for j in range(k + 1, 9))
        if 1 / net(now, k, r) <= waiting:                                # utility 1 - 1/V: no later month is better
            return k, float(net(now, k, r))
    return 8, float(net(C.price[(u, t0 + 8)] / p0, 8, r))


def safety(C, way, u, s, shared):
    t0 = 12 * s + C.harvest[u] - 1; r = RATE[t0]; p0 = C.price[(u, t0)]; b = C.reference(u, s)
    for k in range(8):
        now = C.price[(u, t0 + k)] / p0; v = float(net(now, k, r)); opt = [(0.0 if v >= b else 1.0, v, v, k)]
        for j in range(k + 1, 9):
            x = np.maximum(net(now * C.ratios(way, u, t0 + k, j - k), j, r), 1e-6)
            opt.append((float(np.mean(x < b)), float(np.mean(x)), float(net(now * math.exp(C.Q[(u, t0 + k, j - k)][9]), j, r)), j))
        safe = [t for t in opt if t[0] <= 0.1 + 1e-12]
        if safe:
            pick = max(safe, key=lambda t: (t[1], -t[3]))
        elif shared:
            pick = max(opt, key=lambda t: (t[2], -t[3]))
        else:
            least = min(t[0] for t in opt); pick = max((t for t in opt if t[0] <= least + 1e-12), key=lambda t: (t[1], -t[3]))
        if pick[3] == k:
            return k, v, b
    return 8, float(net(C.price[(u, t0 + 8)] / p0, 8, r)), b


def intervals(x, seed=71):
    """Two 90 percent intervals for the mean of the yearly numbers: sign patterns of whole years (by bisection) and studentized bootstrap."""
    x = np.asarray(x, float); n = len(x); g = np.random.default_rng(seed); S = np.vstack([np.ones(n), g.choice([-1.0, 1.0], size=(199_999, n))])

    def p_up(z):
        return float(np.mean(S @ z >= z.sum() - 1e-9))
    lo, hi = [x.min() - 1, x.mean()], [x.mean(), x.max() + 1]
    for _ in range(40):
        c = sum(lo) / 2; lo = [c, lo[1]] if p_up(x - c) <= 0.05 else [lo[0], c]
        c = sum(hi) / 2; hi = [hi[0], c] if p_up(c - x) <= 0.05 else [c, hi[1]]
    B = x[g.integers(0, n, size=(200_000, n))]; se = x.std(ddof=1) / math.sqrt(n); sb = B.std(axis=1, ddof=1) / math.sqrt(n); ok = sb > 0
    t = (B.mean(axis=1)[ok] - x.mean()) / sb[ok]; a, b = np.quantile(t, [0.05, 0.95])
    return [float(lo[0]), float(hi[1])], [float(x.mean() - b * se), float(x.mean() - a * se)]


def row_of_table(L, U):
    if L > -1 and U < 1:
        return 2 if L > 0 else 3 if U < 0 else 1
    if L > -1:
        return 4 if L > 0 else 5
    return 6 if U < 0 else 7


def yearly(T, a, b):
    """One number per harvest year, times 100: way a minus way b, averaged over the states of each crop and then over the three crops."""
    m = {}
    for k, v in T.items():                                               # keys: (way, crop, state, year) or (fallback, way, crop, state, year)
        m.setdefault((k[:-3], k[-3], k[-1]), []).append(v)
    return np.array([100 * np.mean([np.mean(m[(a, c, s)]) - np.mean(m[(b, c, s)]) for c in ITEM]) for s in YEARS])


if __name__ == '__main__':
    J = json.load(open(os.path.join(RES, 'us_results.json')))['all crops']; stored = {}
    with opened(os.path.join(RES, 'us_rows.csv.gz')) as f:
        for r in csv.DictReader(f):
            if r['forecaster'] == 'ens' and ((r['rule'] == 'B' and r['variant'] == 'base' and float(r['gamma']) == 2) or r['rule'] == 'SF'):
                stored[(r['rule'] if r['rule'] == 'B' else r['variant'], r['way'], r['unique_id'], int(r['season']))] = (int(float(r['k'])), float(r['V']))
    crops = {c: Crop(c) for c in ITEM}; V, below, compared, different, left = {}, {}, 0, [], []
    for c, C in crops.items():
        done, out = C.cells(); left += out
        for u, s in done:
            for w in WAYS:
                k, v = monthly(C, w, u, s); V[(w, c, u, s)] = v; sales = [('B', k, v)]
                if C.reference(u, s) is not None and w in ('median', 'recal', 'pr36'):
                    for name, shared in (('base', False), ('common fallback', True)):
                        k, v, b = safety(C, w, u, s, shared); sales.append((name, k, v)); below[(name, w, c, u, s)] = float(v < b - 1e-12)
                for name, k, v in sales:
                    compared += 1; z = stored.get((name, w, u, s))
                    if z is None or z[0] != k or abs(z[1] - v) > 2e-6:
                        different.append((name, w, u, s, k, round(v, 6), z))
        print(c, len(C.states), 'states,', len(done), 'state-seasons,', C.incomplete, 'forecasts without all seven models', flush=True)
    if '--store' in sys.argv:
        with opened(ENSEMBLE, 'wt') as f:
            g = csv.writer(f, lineterminator='\n'); g.writerow(['unique_id', 'origin', 'h'] + [f'q{p:.2f}' for p in P19])
            for C in crops.values():
                for (u, o, h), q in sorted(C.Q.items()):
                    g.writerow([u, f'{o // 12}-{o % 12 + 1:02d}', h] + [f'{x:.6f}' for x in q])
    print('sales compared:', compared, '| different:', len(different)); [print('  ', d) for d in different[:15]]
    d = yearly(V, ('pr36',), ('recal',)); d[np.abs(d) < 1e-9] = 0; flip, boot = intervals(d); L, U = min(flip[0], boot[0]), max(flip[1], boot[1])
    out = dict(sales_compared=compared, different=len(different), state_seasons=len({k[1:] for k in V}), left_out=len(left), mean=float(d.mean()), median=float(np.median(d)), by_year={str(s): float(x) for s, x in zip(YEARS, d)},
               sign_flip=flip, studentized_bootstrap=boot, combined=[L, U], case=row_of_table(L, U), secondary={})
    p = J['primary']; print(f"recent errors - model distribution: {d.mean():+.4f} (registered program {p['mean']:+.4f}); sign patterns {flip[0]:+.3f} to {flip[1]:+.3f} ({p['ci90'][0]:+.3f} to {p['ci90'][1]:+.3f}); "
                              f"bootstrap {boot[0]:+.3f} to {boot[1]:+.3f} ({p['boot_t90'][0]:+.3f} to {p['boot_t90'][1]:+.3f}); case {out['case']} ({p['verdict']})")
    for name, x in (('S1', yearly(V, ('recal',), ('median',))), ('S2', yearly(V, ('pr36',), ('pr',))), ('S3', yearly(below, ('base', 'median'), ('base', 'recal'))), ('S4', yearly(below, ('common fallback', 'median'), ('common fallback', 'recal')))):
        x[np.abs(x) < 1e-9] = 0; a, b = intervals(x); t = J['secondary'][name]; out['secondary'][name] = dict(mean=float(x.mean()), sign_flip=a, studentized_bootstrap=b)
        print(f"{name}: {x.mean():+.4f} (registered program {t['mean']:+.4f}); sign patterns {a[0]:+.3f} to {a[1]:+.3f} ({t['ci90'][0]:+.3f} to {t['ci90'][1]:+.3f}); bootstrap {b[0]:+.3f} to {b[1]:+.3f} ({t['boot_t90'][0]:+.3f} to {t['boot_t90'][1]:+.3f})")
        assert abs(x.mean() - t['mean']) < 1e-4
    json.dump(out, open(os.path.join(RES, 'check_us.json'), 'w'), indent=1)
    assert not different and abs(d.mean() - p['mean']) < 1e-4 and f"case {out['case']}:" in p['verdict']
    print('the second program agrees with the registered one')
