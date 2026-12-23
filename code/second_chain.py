"""
Added in v1.22: the main comparison of the paper (Table 4) computed a second time by a program that shares no code with the
other scripts. It starts from the stored forecasts of the eleven models and ends with the sales:

  model quantiles (prices) -> log price ratios -> equal-weight ensemble -> recalibration factor of each market -> errors of past
  forecasts, pooled over the five markets -> 100 levels with straight tails -> monthly sell-or-wait rule (gamma 2) and the
  safety-first rule with its own and with the shared fallback -> value at the prices that followed

for the six ways of giving advice in the 60 market-seasons, 2013-2025. Then the season differences, their means, the sign-flip
intervals (by bisection on the p-value, not by order statistics) and the sales below cost. Last, the forecast scores of the
descriptions of risk (risk_scores.py): quantile scores over all forecasts from April 2013, and the Brier score and the CRPS of the
shortfall below the cost over all options of the safety-first farmer, the CRPS from its definition with all pairs of points.
Every sale month and value must equal the stored one (results/risk_information_rows.csv.gz and safety_first_audit_rows.csv);
the script stops if one does not. Months are whole numbers here (12 x year + month - 1), not pandas periods.
Output: results/second_chain.json
"""
import csv
import gzip
import itertools
import json
import math
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES, DER = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data', 'derived')
MARKETS = ['Lahore', 'Multan', 'Karachi', 'Peshawar', 'Quetta']
ELEVEN = {'snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5'}
LEVELS = [round(0.05 * i, 2) for i in range(1, 20)]
LOSS = FEE = 0.003


def month(text):
    return 12 * int(text[:4]) + int(text[5:7]) - 1


def rows(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', newline='') as f:
        yield from csv.DictReader(f)


# ---- inputs: prices, imputed months, policy rate, cost of production, the eleven models' quantiles
series = {'wfp_wheat_' + m: m for m in MARKETS}
price = {(series[r['unique_id']], month(r['ds'])): float(r['y']) for r in rows(os.path.join(DER, 'colab_panel.csv')) if r['unique_id'] in series}
filled = {(series[r['unique_id']], month(r['ds'])) for r in rows(os.path.join(DER, 'panel_flags.csv')) if r['unique_id'] in series and r['imputed'] == 'True'}
policy = {month(r['month']): float(r['policy_rate_pct']) / 100 for r in rows(os.path.join(DER, 'monthly_panel.csv')) if r['policy_rate_pct']}
cost = {int(r['season']): float(r['cost_market_with_rent_rs40kg']) for r in rows(os.path.join(ROOT, 'data', 'compiled', 'wheat_cost_of_production.csv'))}
members = {}
for name in ('local_forecasts.csv.gz', 'colab_forecasts.csv.gz'):
    for r in rows(os.path.join(RES, name)):
        if r['unique_id'] in series and r['model'] in ELEVEN:
            m, o, h = series[r['unique_id']], month(r['origin']), int(r['h'])
            q = sorted(math.log(float(r[f'q{p:.2f}']) / price[(m, o)]) for p in LEVELS)
            members.setdefault((m, o, h), {})[r['model']] = q
Q = {k: np.mean([v[n] for n in sorted(v)], axis=0) for k, v in members.items() if len(v) == 11}


def outcome(m, o, h):
    """Log price change from origin o to o + h, or None if not observed or if a filled month is involved."""
    if (m, o + h) not in price or (m, o) in filled or (m, o + h) in filled:
        return None
    return math.log(price[(m, o + h)] / price[(m, o)])


# ---- recalibration: before each origin's forecasts are issued, the outcomes that became known in that month are judged
factor = {}
origins = sorted({k[1] for k in Q})
for m in MARKETS:
    log_w, issued = 0.0, {}
    for o in origins:
        misses = []
        for h in range(1, 13):
            if (m, o - h, h) in issued:
                y = outcome(m, o - h, h)
                if y is not None:
                    lo, hi = issued[(m, o - h, h)]; misses.append(1.0 if y < lo or y > hi else 0.0)
        if misses:
            log_w += 0.1 * (sum(misses) / len(misses) - 0.2)
        for h in range(1, 13):
            if (m, o, h) in Q:
                q, w = Q[(m, o, h)], math.exp(log_w)
                factor[(m, o, h)] = w; issued[(m, o, h)] = (q[9] + w * (q[1] - q[9]), q[9] + w * (q[17] - q[9]))

# ---- errors of past forecasts, by horizon: (origin, month in which the outcome is known, outcome minus median)
errors = {h: [] for h in range(1, 13)}
for (m, o, h), q in Q.items():
    y = outcome(m, o, h)
    if y is not None and o >= month('2010-01'):
        errors[h].append((o, o + h, y - q[9]))


def spread(o, h, window):
    """The 19 quantiles of the centered errors known at origin o (linear between order statistics)."""
    e = sorted(x for a, b, x in errors[h] if b <= o and (window is None or a > o - window))
    n = len(e); mid = (e[(n - 1) // 2] + e[n // 2]) / 2
    out = []
    for p in LEVELS:
        pos = p * (n - 1); i = int(math.floor(pos)); j = min(i + 1, n - 1)
        out.append(e[i] + (pos - i) * (e[j] - e[i]) - mid)
    return np.array(out)


def hundred(q):
    """19 quantiles to 100 levels (0.005 ... 0.995): straight lines between them and beyond the two outermost on each side."""
    q = sorted(q); out = []
    for i in range(100):
        p = (i + 0.5) / 100
        j = 0 if p < 0.05 else 17 if p > 0.95 else min(int((p - 0.05) / 0.05 + 1e-9), 17)
        out.append(q[j] + (p - LEVELS[j]) * (q[j + 1] - q[j]) / 0.05)
    return np.array(out)


def ratios(way, m, o, h):
    q = Q[(m, o, h)]; med = q[9]
    if way == 'median':
        return np.exp(np.array([med]))
    if way == 'mean':
        return np.array([np.exp(hundred(np.round(med + factor[(m, o, h)] * (q - med), 5))).mean()])
    new = {'raw': lambda: q, 'recal': lambda: med + factor[(m, o, h)] * (q - med), 'pr': lambda: med + spread(o, h, None), 'pr36': lambda: med + spread(o, h, 36)}[way]()
    return np.exp(hundred(new))


def net(R, k, r):
    return (R * (1 - LOSS) ** k - FEE * k) / (1 + r) ** (k / 12)


def monthly_rule(way, m, s):
    may = month(f'{s}-05'); r = policy[may] + 0.05; p0 = price[(m, may)]
    for k in range(8):
        now = price[(m, may + k)] / p0
        # with gamma 2, utility is 1 - 1/V: selling now is compared with the mean of 1/V of every later month
        later = min(float(np.mean(1 / np.maximum(net(now * ratios(way, m, may + k, j - k), j, r), 1e-6))) for j in range(k + 1, 9))
        if 1 / net(now, k, r) <= later:
            return k, float(net(now, k, r))
    return 8, float(net(price[(m, may + 8)] / p0, 8, r))


def safety_rule(way, m, s, shared):
    may = month(f'{s}-05'); r = policy[may] + 0.05; p0 = price[(m, may)]; b = cost[s] / p0
    for k in range(8):
        now = price[(m, may + k)] / p0; v = float(net(now, k, r))
        opt = [(0 if v >= b else 1, v, v, k)]                       # chance of a sale below cost, expected value, value at the median, month
        for j in range(k + 1, 9):
            x = np.maximum(net(now * ratios(way, m, may + k, j - k), j, r), 1e-6)
            opt.append((float(np.mean(x < b)), float(np.mean(x)), float(net(now * math.exp(Q[(m, may + k, j - k)][9]), j, r)), j))
        safe = [t for t in opt if t[0] <= 0.1 + 1e-12]
        if safe:
            pick = max(safe, key=lambda t: (t[1], -t[3]))
        elif shared:
            pick = max(opt, key=lambda t: (t[2], -t[3]))
        else:
            least = min(t[0] for t in opt); pick = max((t for t in opt if t[0] <= least + 1e-12), key=lambda t: (t[1], -t[3]))
        if pick[3] == k:
            return k, v, b
    return 8, float(net(price[(m, may + 8)] / p0, 8, r)), b


def flip_p(x, d):
    """Share of the 2^13 sign patterns whose mean of (x - d) is at least the observed one."""
    y = np.asarray(x) - d
    return float(np.mean(PAT @ y >= y.sum() - 1e-9))


def interval(x):
    """The shifts that neither one-sided test at 5 percent rejects, by bisection."""
    x = np.asarray(x); lo_a, lo_b = x.min() - 1, x.mean(); hi_a, hi_b = x.mean(), x.max() + 1
    for _ in range(60):
        c = (lo_a + lo_b) / 2; lo_a, lo_b = (c, lo_b) if flip_p(x, c) <= 0.05 else (lo_a, c)
        c = (hi_a + hi_b) / 2; hi_a, hi_b = (hi_a, c) if flip_p(-x, -c) <= 0.05 else (c, hi_b)
    return [float(lo_b), float(hi_a)]


def scores(cells):
    """Mean scores of the six ways: the median and the mean alone, the past errors, the distribution as issued and recalibrated."""
    ways = ['median', 'mean', 'pr', 'pr36', 'raw', 'recal']; tau = np.array(LEVELS); total = {w: np.zeros(3) for w in ways}; n = 0; memo = {}
    for (m, o, h), q in Q.items():
        y = outcome(m, o, h)
        if o < month('2013-04') or y is None:
            continue
        n += 1; med = q[9]
        for win in (None, 36):
            if (o, h, win) not in memo:
                memo[(o, h, win)] = spread(o, h, win)
        rec = med + factor[(m, o, h)] * (q - med)
        for w, f in (('median', np.full(19, med)), ('mean', np.full(19, math.log(np.exp(hundred(rec)).mean()))), ('pr', med + memo[(o, h, None)]), ('pr36', med + memo[(o, h, 36)]), ('raw', q), ('recal', rec)):
            e = y - f; loss = 2 * np.where(e >= 0, tau * e, (tau - 1) * e)
            total[w] += [loss.mean(), (loss * (1 - tau) ** 2).mean(), (loss * tau ** 2).mean()]
    out = {w: dict(forecasts=n, quantile_score=float(t[0] / n), lower_tail=float(t[1] / n), upper_tail=float(t[2] / n)) for w, t in total.items()}
    for w in ways:
        brier, crps = [], []
        for m, s in cells:
            may = month(f'{s}-05'); r = policy[may] + 0.05; p0 = price[(m, may)]; b = cost[s] / p0
            for k in range(8):
                now = price[(m, may + k)] / p0
                for j in range(k + 1, 9):
                    v = np.maximum(net(now * ratios(w, m, may + k, j - k), j, r), 1e-6); y = float(net(price[(m, may + j)] / p0, j, r))
                    brier.append((float(np.mean(v < b)) - (1.0 if y < b else 0.0)) ** 2)
                    short = np.maximum(b - v, 0); crps.append(float(np.mean(np.abs(short - max(b - y, 0))) - 0.5 * np.mean(np.abs(short[:, None] - short[None, :]))))
        out[w].update(options=len(brier), brier_below_cost=float(np.mean(brier)), crps_shortfall_pct=float(100 * np.mean(crps)))
    return out


PAT = np.array(list(itertools.product((-1.0, 1.0), repeat=13)))

if __name__ == '__main__':
    WAYS = ['median', 'mean', 'pr', 'pr36', 'raw', 'recal']
    cells = [(m, s) for s in range(2013, 2026) for m in MARKETS if (m, month(f'{s}-05'), 8) in Q]
    assert len(cells) == 60
    stored = {(r['way'], series[r['unique_id']], int(r['season'])): r for r in rows(os.path.join(RES, 'risk_information_rows.csv.gz'))}
    audit = {(r['way'], series[r['unique_id']], int(r['season'])): r for r in rows(os.path.join(RES, 'safety_first_audit_rows.csv')) if r['setting'] == 'main' and r['fallback'] == 'median'}
    V, below, compared, different = {}, {}, 0, []
    for w in WAYS:
        n_own = n_shared = 0
        for m, s in cells:
            k, v = monthly_rule(w, m, s); ko, vo, b = safety_rule(w, m, s, False); ks, vs, _ = safety_rule(w, m, s, True)
            t, a = stored[(w, m, s)], audit[(w, m, s)]
            for name, mine, theirs in (('rule B', (k, v), (t['k_B'], t['V_B'])), ('safety first', (ko, vo), (t['k_SF'], t['V_SF'])), ('safety first, shared fallback', (ks, vs), (a['k'], a['V']))):
                compared += 1
                if mine[0] != int(float(theirs[0])) or abs(mine[1] - float(theirs[1])) > 1e-6:
                    different.append((name, w, m, s, mine, theirs))
            V[(w, m, s)] = v; n_own += vo < b - 1e-12; n_shared += vs < b - 1e-12
        below[w] = [n_own, n_shared]
    print('sales compared:', compared, '| different:', len(different)); [print('  ', d) for d in different[:10]]
    assert not different
    season = {w: np.array([100 * np.mean([V[(w, m, s)] for m, t in cells if t == s]) for s in range(2013, 2026)]) for w in WAYS}
    out = dict(sales_compared=compared, different=len(different), market_seasons=len(cells), below_cost_own_and_shared_fallback=below, contrasts={})
    for a, b in (('recal', 'median'), ('pr36', 'recal'), ('pr36', 'median'), ('pr', 'recal'), ('mean', 'recal'), ('raw', 'recal')):
        x = season[a] - season[b]; x[np.abs(x) < 1e-6] = 0.0
        out['contrasts'][f'{a} - {b}'] = dict(mean=float(x.mean()), interval_90=interval(x), p_one_sided=flip_p(x, 0.0), seasons_up=int((x > 0).sum()), seasons_down=int((x < 0).sum()),
                                              by_season={str(2013 + i): round(float(v), 6) for i, v in enumerate(x)})
        print(f"{a} - {b}: {x.mean():+.4f}, 90% {out['contrasts'][f'{a} - {b}']['interval_90']}")
    out['scores'] = scores(cells); first = json.load(open(os.path.join(RES, 'risk_scores.json')))['scores']
    for w, t in out['scores'].items():
        for mine, theirs in (('forecasts', 'forecasts'), ('quantile_score', 'quantile score, all'), ('lower_tail', 'quantile score, lower tail'), ('upper_tail', 'quantile score, upper tail'), ('options', 'options'),
                             ('brier_below_cost', 'Brier score, sale below cost'), ('crps_shortfall_pct', 'CRPS of the shortfall, percent of the May price')):
            assert abs(t[mine] - first[w][theirs]) < 2e-4 * max(1.0, abs(t[mine])), (w, mine, t[mine], first[w][theirs])
        print(w, {k: round(v, 5) for k, v in t.items()})
    json.dump(out, open(os.path.join(RES, 'second_chain.json'), 'w'), indent=1)
    print('below cost (own fallback, shared fallback):', below)
