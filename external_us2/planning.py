"""
Planning calculation for the second test (Section 8 of PROTOCOL.md). It uses the stored sales of the first three crops (us_split_sales.csv.gz and us_orders_sales.csv.gz in
external_us/results) and no price of the new crops.

Each artificial study has as many crops and states as the record counter of the USDA database promises. Every new crop behaves like one of the first three, drawn at random; its states and the 42
harvests are drawn with replacement. The interval is the combined one of the protocol, with fewer random draws (1,999 sign patterns, 999 bootstrap samples). Worlds: the pattern of the first crops is
true; the gain of step 1 is half as large; no crop has a gain (then step 1 holds only by mistake); the shape is worth or costs exactly a quarter of a percent in every crop (then step 2 holds only by
mistake). In all but the first the yearly numbers of a study are moved by the difference between the wanted value and the mean of the drawn crops.
Output: results/planning.json
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); G, DRAWS, YEARS, MARGIN = 4, 10000, 42, 0.25
PLANS = {'4 crops with 4, 4, 8 and 5 states (the counts)': (4, 4, 8, 5), '4 crops with 3 states each': (3, 3, 3, 3), '3 crops with 4, 8 and 5 states': (4, 8, 5), '3 crops with 3 states each': (3, 3, 3), '2 crops with 8 and 5 states': (8, 5)}
PAIRS = {'N - H': ('own size', 'half'), 'D - N': ('recal', 'own size'), 'D - M': ('recal', 'median'), 'Z - H': ('size', 'half'), 'N - Y': ('own size', 'Y'), 'O - M': ('O', 'median'), 'O - H': ('O', 'half')}
FIX = np.random.default_rng(1); A = np.vstack([np.zeros(YEARS), (FIX.random((1999, YEARS)) < 0.5)]); N = A.sum(1); KEEP = N > 0; ORDER = int(np.floor(0.05 * len(A) + 1e-9)) - int((~KEEP).sum()) + 1; BOOT = FIX.integers(0, YEARS, (999, YEARS))


def money(u):
    """Yearly contributions to the sure amount, in percent."""
    c = (1 - 3 * u.mean()) ** (-1 / 3); return 100 * (c + c ** G * (u - u.mean()))


def ends(x):
    m = np.sort((A[KEEP] @ x) / N[KEEP]); b = x[BOOT]; se = x.std(ddof=1) / YEARS ** 0.5; t = (b.mean(1) - x.mean()) / (b.std(1, ddof=1) / YEARS ** 0.5); q = np.quantile(t, (0.05, 0.95))
    return min(m[ORDER - 1], x.mean() - q[1] * se), max(m[-ORDER], x.mean() - q[0] * se)


def sales(before):
    X = pd.read_csv(os.path.join(HERE, '..', 'external_us', 'results', 'us_split_sales.csv.gz')); X = X[(X.before == before) & ((X.gamma == G) | (X.way == 'median'))]
    V = X.pivot(index=['group', 'place', 'season'], columns='way', values='V'); V['half'] = 0.5 + 0.5 * V['median']
    W = pd.read_csv(os.path.join(HERE, '..', 'external_us', 'results', 'us_orders_sales.csv.gz')); W = W[(W.before == before) & (W.gamma == G)].pivot(index=['group', 'place', 'season'], columns='farmer', values='V'); V = V.join(W[['O', 'Y']]); U = (V ** (1 - G) - 1) / (1 - G); out = {}
    for c in ('wheat', 'corn', 'soybeans'):                                         # a state without a sale in some year (a missing price) gets the mean of the other states of its crop
        out[c] = {}
        for w in U:
            a = U.loc[c][w].unstack('season').to_numpy(); out[c][w] = np.where(np.isnan(a), np.nanmean(a, axis=0), a)
    return out


def studies(P, plan, rng):
    """For every artificial study and difference: lower end, mean, upper end, and the mean of the drawn crops over all their states and harvests."""
    names, out = list(P), {k: np.empty((DRAWS, 4)) for k in PAIRS}; own = {c: {k: float((money(P[c][a].mean(0)) - money(P[c][b].mean(0))).mean()) for k, (a, b) in PAIRS.items()} for c in names}
    for i in range(DRAWS):
        y = rng.integers(0, YEARS, YEARS); U = {w: np.zeros(YEARS) for w in ('median', 'half', 'own size', 'recal', 'size', 'O', 'Y')}; drawn = []
        for n in plan:
            c = names[rng.integers(0, 3)]; drawn.append(c); s = rng.integers(0, len(P[c]['half']), n)
            for w in U:
                U[w] += P[c][w][s][:, y].mean(axis=0) / len(plan)
        C = {w: money(u) for w, u in U.items()}
        for k, (a, b) in PAIRS.items():
            d = C[a] - C[b]; lo, hi = ends(d); out[k][i] = lo, d.mean(), hi, np.mean([own[c][k] for c in drawn])
    return out


def main():
    J = {'studies': DRAWS}
    for before, time in ((0, 'in the month of the sale'), (1, 'a month before the sale')):
        P = sales(before); J[time] = {}
        for name, plan in PLANS.items():
            R = studies(P, plan, np.random.default_rng(2028)); (l1, _, h1, m1), (l2, _, h2, m2) = R['N - H'].T, R['D - N'].T; one, two = l1 > 0, (l2 > -MARGIN) & (h2 < MARGIN); q, p = m2 - MARGIN, m2 + MARGIN
            o = {'step 1 holds': one, 'both steps hold': one & two, 'step 1 holds if the gain is half as large': l1 - m1 / 2 > 0, 'step 1 holds although no crop has a gain': l1 - m1 > 0, 'step 2 would hold although the shape is worth 0.25': (l2 - q > -MARGIN) & (h2 - q < MARGIN), 'step 2 would hold although the shape costs 0.25': (l2 - p > -MARGIN) & (h2 - p < MARGIN),
                 'interval of step 1 below zero although the pattern is true': h1 < 0, **{f'{k} above zero': R[k][:, 0] > 0 for k in list(PAIRS)[2:]}}
            J[time][name] = {**{k: round(float(np.mean(v)), 4) for k, v in o.items()}, 'half of the length of the interval, step 1': round(float(np.median(h1 - l1)) / 2, 3), 'the same, step 2': round(float(np.median(h2 - l2)) / 2, 3)}; print(time, '|', name, '|', J[time][name], flush=True)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True); json.dump(J, open(os.path.join(HERE, 'results', 'planning.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
