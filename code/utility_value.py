"""
Exploratory (added in v1.30, with additions in v1.31 and v1.32; defined in docs/analysis_spec_v1.30.md, _v1.31.md and _v1.32.md before it was run; reviews had already
shown the main numbers): what is the advice worth to the farmer who decides?

The paper's farmers dislike risk: they decide by expected utility. Its main comparisons, planned and registered, count the average money that a sale
brings. Here a farmer with risk aversion gamma decides by the monthly rule and is scored by the same utility: the mean of u(V), with V the value of the
sale relative to a sale at harvest and u(V) = (V^(1 - gamma) - 1) / (1 - gamma), log V for gamma 1. Differences are multiplied by 100: u has slope one at
V = 1, so a hundredth of utility is worth about one point of the harvest price.

  ways        M the median treated as certain; D the recalibrated distribution (recal); R the median plus the errors of the last 36 months (pr36); A the median
              plus all past errors (pr); raw the distribution as issued; S one number: median x exp(-(gamma - 1) s2 / 2), treated as certain, with s2 the variance of those errors
  yardsticks  utility and money (mean of V), for gamma 1 to 5; one test over all five; spread of the sale values; benchmarks without a forecast
  spread      the spread of the distribution as issued, multiplied by 0 to 3
  noise       D against D with all quantiles shifted by a random number for each place and month
  option      a rule that knows that it may decide again next month: a random walk through the forecast's own quantiles, solved backward on a grid
  plans       sales that are spread over the harvest year without a forecast, a whole family of them (v1.31)
  wealth      the same farmer if the crop is only a part of his wealth (v1.31)
  earlier     every decision a month before the sale, by utility: over a sale at harvest, between the ways, and the change from the usual timing (v1.32)
  after a third review (part 7 of the first file named above): sure amounts with samples of whole harvests, the choice of a month apart from its value, the gain at
              gamma 4 minus the gain at gamma 2, the planned grid with gamma 0, one place at a time, the discount against the distribution, every gain without one harvest
The functions are also used by external_us/us_utility.py. Nothing is fitted and no price is downloaded.
Outputs: results/utility_value.json, results/utility_value_sales.csv
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

import decisions_v3 as DV
import paired_tests as PT
from paths import RESULTS

GAMMAS = (1, 2, 3, 4, 5)
SPREADS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3)
NOISE, DRAWS, SEED = (0.005, 0.01, 0.02), 200, 2026
CREDIT, LOSS = DV.COSTS['base']; STORE = DV.C_STORE
PAIR = [(k, j) for k in range(8) for j in range(k + 1, 9)]                       # month of the decision, month of a later sale
K0, J0 = np.array([k for k, _ in PAIR]), np.array([j for _, j in PAIR])
LAGGED = [(k, j) for k in range(8) for j in range(k, 9)]                         # decision at the start of month k on the forecast of month k - 1
KL, JL = np.array([k for k, _ in LAGGED]), np.array([j for _, j in LAGGED])
CONTRASTS = {'D - M': ('recal', 'median'), 'R - M': ('pr36', 'median'), 'R - D': ('pr36', 'recal'), 'raw - M': ('raw', 'median'),
             'S - M': ('one number', 'median'), 'S - D': ('one number', 'recal'), 'S - R': ('one number', 'pr36'),
             'A - M': ('pr', 'median'), 'A - D': ('pr', 'recal'), 'R - A': ('pr36', 'pr')}
TOL = 1e-9
SAMPLES, CHOSEN = 50000, (1, 2, 4)
RHO, PART = (2, 4, 6), (1, 0.5, 0.25)                                           # risk aversion over wealth, share of the crop in wealth


def util(v, g):
    v = np.maximum(v, 1e-6)
    return np.log(v) if g == 1 else (v ** (1 - g) - 1) / (1 - g)


def levels(p):
    """Matrix that turns 19 quantiles into the quantiles at the levels p: straight lines between them and beyond the outermost two (decisions_v3.to100)."""
    p = np.asarray(p, float); M = np.zeros((len(p), 19)); j = np.clip(np.searchsorted(DV.QL, p, side='right') - 1, 0, 17); a = (p - DV.QL[j]) / (DV.QL[j + 1] - DV.QL[j])
    M[np.arange(len(p)), j] = 1 - a; M[np.arange(len(p)), j + 1] = a
    return M


HUNDRED = levels(DV.TAU)


class Study:
    """index: place, group, season, first (calendar number of the harvest month); R: n x 9 price ratios; r: interest; q[way]: n x 36 x 19 quantiles of the log price
    change from month k to month j; s2: n x 36 variances of the recent errors; lag[way]: n x 44 x 19, forecasts issued a month before; fixed: the best past month."""

    def __init__(self, index, R, r, q, s2, lag, lag_s2, fixed):
        self.index, self.R, self.r, self.q, self.s2, self.lag, self.lag_s2, self.fixed = index.reset_index(drop=True), R, r, {w: np.sort(z, axis=2) for w, z in q.items()}, s2, {w: np.sort(z, axis=2) for w, z in lag.items()}, lag_s2, fixed
        n = self.index.groupby(['group', 'season']).place.transform('size').to_numpy(); self.years = np.sort(self.index.season.unique())
        self.w = 1 / (len(self.years) * self.index.group.nunique() * n); assert abs(self.w.sum() - 1) < 1e-9
        self.now = np.column_stack([self.net(R[:, k], k) for k in range(9)]); self.at = np.searchsorted(self.years, self.index.season.to_numpy())
        self.known = {}                                                             # (way, gamma): sales taken from a stored run (external_us/us_utility.py)

    def net(self, ratio, k, rows=slice(None)):
        r = self.r[rows].reshape((-1,) + (1,) * (np.ndim(ratio) - 1))
        return (ratio * (1 - LOSS) ** k - STORE * k) / (1 + r) ** (k / 12)

    def waiting(self, z):
        """Values of waiting from month k to month j for log price changes z (n x 36 x levels)."""
        j = J0[None, :, None]
        return ((self.R[:, K0][:, :, None] * np.exp(z)) * (1 - LOSS) ** j - STORE * j) / (1 + self.r[:, None, None]) ** (j / 12)

    def annual(self, x):
        """One number per harvest: places, then groups."""
        return len(self.years) * np.bincount(self.at, self.w * x, len(self.years))

    def z(self, way, g):
        """Log price changes at the levels that a way uses; one level if it treats a number as certain."""
        m = self.q['raw'][:, :, 9:10]
        return m if way == 'median' else m - (g - 1) * self.s2[:, :, None] / 2 if way == 'one number' else self.q[way] @ HUNDRED.T

    def pick(self, sell):
        k = np.where(sell.any(1), sell.argmax(1), 8)
        return k, self.now[np.arange(len(k)), k]

    def monthly(self, X, g, u=util):
        """Rule B: sell in the first month in which selling is worth at least as much as the best later month."""
        w = u(X, g).mean(2); best = np.column_stack([w[:, K0 == k].max(1) for k in range(8)])
        return self.pick(u(self.now[:, :8], g) >= best)

    def sales(self, way, g):
        way = 'median' if way == 'one number' and g == 1 else way                   # at gamma 1 the discount rule is the median itself (v1.33)
        return self.known[way, g] if (way, g) in self.known else self.monthly(self.waiting(self.z(way, g)), g)

    def lagged(self, way, g):
        """Every decision a month before the sale (execution_lag.decide_lag): at the start of month k the price of month k is itself a forecast."""
        q = self.lag['raw' if way in ('median', 'one number') else way]; m = q[:, :, 9:10]
        z = m if way == 'median' else m - (g - 1) * self.lag_s2[:, :, None] / 2 if way == 'one number' else q @ HUNDRED.T
        base = np.where(KL == 0, 1.0, self.R[:, np.maximum(KL - 1, 0)])[:, :, None]; d = np.exp(z); j = JL[None, :, None]; disc = (1 + self.r[:, None, None]) ** (j / 12)
        first = d[:, [LAGGED.index((0, 0))], :]                                     # forecast price of the harvest month, for the storage cost of the first decision
        X = (base * d * (1 - LOSS) ** j - STORE * j * np.where(KL[None, :, None] == 0, first, 1.0)) / disc; w = util(X, g).mean(2)
        sell = np.column_stack([w[:, LAGGED.index((k, k))] >= w[:, (KL == k) & (JL > k)].max(1) for k in range(8)])
        return self.pick(sell)

    def option(self, way, g, step=0.1, reach=6.0):
        """The farmer knows that he may decide again every month. W is a random walk with standard normal steps; h months ahead the log price change is the
        forecast's quantile at the level of W / sqrt(h), cut at the levels 0.005 and 0.995 as in the monthly rule. Solved backward on a grid of W."""
        x = np.arange(-reach * np.sqrt(8), reach * np.sqrt(8) + step / 2, step); T = norm.pdf((x[None, :] - x[:, None])); T /= T.sum(1, keepdims=True); start = norm.pdf(x); start /= start.sum()
        L = {h: levels(np.clip(norm.cdf(x / np.sqrt(h)), DV.TAU[0], DV.TAU[-1])) for h in range(1, 9)}; sell = np.zeros((len(self.r), 8), bool)
        for k in range(8):
            v = None
            for j in range(8, k, -1):
                pay = util(self.net(self.R[:, k:k + 1] * np.exp(self.q[way][:, PAIR.index((k, j))] @ L[j - k].T), j), g)
                v = pay if v is None else np.maximum(pay, v @ T.T)
            sell[:, k] = util(self.now[:, k], g) >= v @ start
        return self.pick(sell)


def line(d, years, combined):
    """Mean of the yearly differences in points with its 90 percent intervals, one-sided p-value and influence."""
    d = np.where(np.abs(d) < TOL, 0.0, d); lo, hi = PT.ci(d) if d.any() else (0.0, 0.0); n, s = len(d), d.sum(); two = [(s - d[i] - d[j]) / (n - 2) for i in range(n) for j in range(i)]; one = (s - d) / (n - 1)
    o = {'mean': float(d.mean()), 'ci90': [lo, hi], 'p': PT.p_greater(d), 'positive': int((d > 0).sum()), 'negative': int((d < 0).sum()), 'zero': int((d == 0).sum()), 'sd': float(d.std(ddof=1)),
         'without one harvest': [float(one.min()), float(one.max())], 'without two harvests': [float(min(two)), float(max(two))], 'most influential harvest': int(years[np.argmax(np.abs(d - d.mean()))])}
    if combined:
        a, b = PT.boot_t_ci(d) if d.any() else (0.0, 0.0); o['wide90'] = [min(lo, a), max(hi, b)]
    return o


def without(d, years, combined):
    """The same without the harvest that lies farthest from the mean."""
    i = int(np.argmax(np.abs(d - d.mean()))); return {'harvest left out': int(years[i]), **line(np.delete(d, i), np.delete(years, i), combined)}


def joint(D):
    """One test over the whole range of gamma. D: harvests x gammas, yearly differences. The t statistic of each gamma, averaged (and the largest); the signs of whole harvests change together.
    A gamma at which every difference is zero (up to the rounding of the stored sales) has the t value zero (v1.33)."""
    D = np.where(np.abs(D).max(0) < 1e-6, 0.0, D); n = len(D); S = PT.flips(n); q = (D ** 2).sum(0); m = (S @ D) / n; t = m / np.sqrt(np.maximum(q - n * m ** 2, 1e-300) / (n - 1) / n); o = t[0]
    return {'t': [float(x) for x in o], 'average': float(o.mean()), 'p, average': float((t.mean(1) >= o.mean() - TOL).mean()), 'largest': float(o.max()), 'p, largest': float((t.max(1) >= o.max() - TOL).mean())}


def tails(S, V, share=0.2):
    """Mean, spread and worst fifth of the sale values in points over a harvest sale, with the weights of the test."""
    i = np.argsort(V, kind='stable'); v, w = V[i], S.w[i]; c = np.cumsum(w); take = np.clip(share - (c - w), 0, w); m = float((S.w * V).sum())
    return {'mean': 100 * (m - 1), 'sd': 100 * float(np.sqrt((S.w * (V - m) ** 2).sum())), 'worst fifth': 100 * (float((take * v).sum()) / share - 1), 'lowest': 100 * (float(V.min()) - 1),
            'share below a harvest sale': 100 * float((S.w * (V < 1 - TOL)).sum())}


def inverse(m, g):
    """The sure value of a sale with the mean utility m."""
    return np.exp(m) if g == 1 else (1 + (1 - g) * m) ** (1 / (1 - g))


def sure(S, sold, blocks):
    """Sure amounts over all harvests: differences in points, with the 5th and 95th percentile of samples of whole harvests (blocks of neighboring harvests; the last is followed by the first)."""
    n = len(S.years); Y = {k: S.annual(util(v, k[1])) for k, (_, v) in sold.items()}; o = {str(g): {} for g in GAMMAS}; pairs = {k: v for k, v in CONTRASTS.items() if k != 'S - R'}
    for g in GAMMAS:
        for lab, (a, b) in pairs.items():
            o[str(g)][lab] = {'difference': 100 * float(inverse(Y[a, g].mean(), g) - inverse(Y[b, g].mean(), g)), 'range': {}}
    for size in blocks:
        rng = np.random.default_rng(SEED); i = ((rng.integers(0, n, (SAMPLES, -(-n // size), 1)) + np.arange(size)).reshape(SAMPLES, -1)[:, :n]) % n; m = {k: inverse(y[i].mean(1), k[1]) for k, y in Y.items()}
        for g in GAMMAS:
            for lab, (a, b) in pairs.items():
                o[str(g)][lab]['range'][str(size)] = [float(x) for x in np.percentile(100 * (m[a, g] - m[b, g]), (5, 95))]
    return o


def third(S, sold, combined):
    """Part 7 of docs/analysis_spec_v1.30.md."""
    score = lambda w, a, b: 100 * util(sold[w, a][1], b); gain = lambda a, b: S.annual(score('recal', a, b) - score('median', a, b)); J = {}
    J['sure amounts'] = sure(S, sold, (1, 2, 3, 5, 7) if len(S.years) > 20 else (1, 2, 3))
    J['chosen at (first), valued at (second)'] = {f'{a}, {b}': line(gain(a, b), S.years, combined) for a in CHOSEN for b in CHOSEN}
    J['advice of gamma 4 minus advice of gamma 2, valued at 4'] = {**line(gain(4, 4) - gain(2, 4), S.years, combined), 'without the harvest farthest from the mean': without(gain(4, 4) - gain(2, 4), S.years, combined)}; J['gain at gamma 4 minus gain at gamma 2'] = line(gain(4, 4) - gain(2, 2), S.years, combined)
    zero = {w: S.sales(w, 0) for w in ('median', 'recal')}; grid = (0, 1, 2, 4); x = np.array(grid) - np.mean(grid)
    y = np.array([S.annual(100 * (zero['recal'][1] - zero['median'][1]))] + [gain(g, g) for g in grid[1:]])
    J['planned grid'] = {'gamma 0': line(y[0], S.years, combined), 'slope over gamma 0, 1, 2, 4': line(x @ y / (x @ x), S.years, combined)}
    at = S.index.assign(i=np.arange(len(S.r))).groupby(['group', 'place']).i.apply(np.array); ce = lambda w, g: at.apply(lambda i: 100 * inverse(util(sold[w, g][1][i], g).mean(), g)).groupby('group').mean().mean()
    J['one place at a time'] = {str(g): {lab: float(ce(a, g) - ce(b, g)) for lab, (a, b) in CONTRASTS.items() if lab in ('D - M', 'R - M', 'S - M', 'A - M')} for g in CHOSEN}
    y = {g: gain(g, g) for g in GAMMAS}; i = int(np.argmax(np.abs(y[4] - y[4].mean()))); J['D - M without the harvest that matters most at gamma 4'] = {'harvest': int(S.years[i]), **{str(g): float(np.delete(y[g], i).mean()) for g in GAMMAS}}
    J['discount against distribution'] = {}
    for g in GAMMAS:
        (ka, va), (kb, vb) = sold['one number', g], sold['recal', g]; share, size = gross(S, ka, kb, va, vb)
        J['discount against distribution'][str(g)] = {'sales in different months': int((ka != kb).sum()), 'different, percent': share, 'gross': size, 'distance when different': 100 * size / share if share else 0.0, 'net': 100 * float((S.w * (va - vb)).sum())}
    return J


def spread_sales(S, sold, combined):
    """Plans without a forecast that spread the sale over the harvest year (part 2 of docs/analysis_spec_v1.31.md): each plan over a sale at harvest, and every way over the plan."""
    v = S.now; best = v[np.arange(len(v)), S.fixed]; both = lambda x, y, g: {'utility': line(S.annual(100 * (util(x, g) - util(y, g))), S.years, combined), 'money': line(S.annual(100 * (x - y)), S.years, combined)}
    plans = {f'equal parts in the first {n} months': v[:, :n].mean(1) for n in range(2, 10)}
    plans |= {'thirds in months 1, 5 and 9': v[:, [0, 4, 8]].mean(1), 'halves in months 1 and 5': v[:, [0, 4]].mean(1), 'halves in months 1 and 9': v[:, [0, 8]].mean(1), 'best past month': best, 'halves at harvest and in the best past month': (v[:, 0] + best) / 2}
    one = np.ones(len(v)); assert np.abs(v[:, 0] - one).max() < TOL
    return {str(g): {name: {'worst fifth': tails(S, p)['worst fifth'], 'over a harvest sale': both(p, one, g), **{f'{w} over it': both(sold[w, g][1], p, g) for w in ('median', 'recal', 'pr36', 'pr', 'one number')}} for name, p in plans.items()} for g in GAMMAS}


def part_of_wealth(S, sold, combined):
    """The crop is a share s of the farmer's wealth at harvest; rho is his risk aversion over wealth (part 3 of docs/analysis_spec_v1.31.md). First-order rule: like gamma = rho s over the sale alone."""
    J = {}
    for rho in RHO:
        J[str(rho)] = {}
        for s in PART:
            u = lambda v, g, s=s: util(1 - s + s * np.maximum(v, 1e-6), g) / s; T = {w: S.monthly(S.waiting(S.z(w, rho)), rho, u) for w in ('median', 'recal', 'pr36', 'pr')}; Y = {w: 100 * u(T[w][1], rho) for w in T}
            if s == 1 and rho in GAMMAS:
                assert max((T[w][0] != sold[w, rho][0]).sum() for w in T) <= 1
            J[str(rho)][f'{s:g}'] = {'rho times s': rho * s, **{lab: line(S.annual(Y[a] - Y['median']), S.years, combined) for lab, a in (('D - M', 'recal'), ('R - M', 'pr36'), ('A - M', 'pr'))}, 'D over a sale at harvest': line(S.annual(Y['recal']), S.years, combined)}
    return J


def earlier(S, sold, combined):
    """Every decision a month before the sale, judged by utility (part 1 of docs/analysis_spec_v1.32.md): each way over a sale at harvest, the differences between the ways, and the paired change from the usual timing."""
    ways, labs, J = ('median', 'recal', 'pr36', 'raw', 'pr', 'one number'), ('D - M', 'R - M', 'A - M', 'S - M', 'R - D', 'A - D', 'S - D'), {}
    for g in GAMMAS:
        T = {w: S.lagged(w, g) for w in ways}; new, old = {w: 100 * util(T[w][1], g) for w in ways}, {w: 100 * util(sold[w, g][1], g) for w in ways}; f = lambda x: line(S.annual(x), S.years, combined)
        J[str(g)] = {'over a harvest sale': {w: {'utility': f(new[w]), 'change': f(new[w] - old[w]), 'money': f(100 * (T[w][1] - 1))} for w in ways},
                     'between the ways': {lab: {'utility': f(new[a] - new[b]), 'change': f(new[a] - new[b] - old[a] + old[b])} for lab, (a, b) in CONTRASTS.items() if lab in labs}}
    return J


def gross(S, V, W, a, b):
    """Share of sales in different months and gross difference in points, with the weights of the test."""
    return 100 * float((S.w * (V != W)).sum()), 100 * float((S.w * np.abs(a - b)).sum())


def arithmetic():
    """How much better a normal distribution scores than its own median treated as certain, over the 19 levels, if its spread is c times the right one."""
    z = norm.ppf(DV.QL); score = lambda c: 2 * float(np.mean(norm.pdf(c * z) + c * z * (norm.cdf(c * z) - DV.QL)))
    return {f'{c:g}': 100 * (1 - score(c) / score(0)) for c in (0.5, 0.75, 1, 1.25, 1.5, 2)}


def analyse(S, combined):
    J, sold = {'cases': len(S.r), 'harvests': len(S.years), 'gamma': {}}, {}
    ways = ['median', 'recal', 'pr36', 'raw', 'pr', 'one number']; U = {}
    parts = {'thirds': S.now[:, [0, 4, 8]].mean(1), 'equal parts': S.now.mean(1), 'best past month': S.now[np.arange(len(S.r)), S.fixed]}
    for g in GAMMAS:
        for w in ways:
            sold[w, g] = S.sales(w, g); U[w, g] = 100 * util(sold[w, g][1], g)
        o = J['gamma'][str(g)] = {'utility': {}, 'money': {}, 'months': {}, 'tails': {}, 'over a harvest sale': {}, 'benchmarks': {}}
        for lab, (a, b) in CONTRASTS.items():
            o['utility'][lab] = line(S.annual(U[a, g] - U[b, g]), S.years, combined); o['money'][lab] = line(S.annual(100 * (sold[a, g][1] - sold[b, g][1])), S.years, combined)
            ka, kb = sold[a, g][0], sold[b, g][0]; o['months'][lab] = {'same': int((ka == kb).sum()), 'earlier': int((ka < kb).sum()), 'later': int((ka > kb).sum())}
        for w in ways:
            o['tails'][w] = tails(S, sold[w, g][1]); o['over a harvest sale'][w] = {'utility': line(S.annual(U[w, g]), S.years, combined), 'money': line(S.annual(100 * (sold[w, g][1] - 1)), S.years, combined)}
        for name, v in parts.items():
            u = 100 * util(v, g); o['benchmarks'][name] = {'tails': tails(S, v), 'over a harvest sale': {'utility': line(S.annual(u), S.years, combined), 'money': line(S.annual(100 * (v - 1)), S.years, combined)},
                                                         **{f'{w} over it': {'utility': line(S.annual(U[w, g] - u), S.years, combined), 'money': line(S.annual(100 * (sold[w, g][1] - v)), S.years, combined)} for w in ('median', 'recal', 'pr36', 'one number')}}
    J['one test over gamma 1 to 5'] = {lab: joint(np.column_stack([S.annual(U[a, g] - U[b, g]) for g in GAMMAS])) for lab, (a, b) in CONTRASTS.items() if lab != 'S - R'}
    # where a gain comes from
    half = S.years >= (2005 if len(S.years) > 20 else 2024); J['parts'] = {}
    for g in (2, 4):
        o = J['parts'][str(g)] = {}
        for lab in ('D - M', 'R - M', 'R - D', 'S - M', 'A - M', 'S - D', 'A - D'):
            a, b = CONTRASTS[lab]; x = U[a, g] - U[b, g]; y = S.annual(x); q = o[lab] = {'by harvest': {int(s): float(v) for s, v in zip(S.years, y)}}
            q['without the harvest farthest from the mean'] = without(y, S.years, combined); la, lb = S.lagged(a, g), S.lagged(b, g); q['a month before the sale'] = line(S.annual(100 * (util(la[1], g) - util(lb[1], g))), S.years, combined)
            if len(S.years) > 20:
                q['1984 to 2004'], q['2005 to 2025'] = line(y[~half], S.years[~half], combined), line(y[half], S.years[half], combined)
                for c in sorted(S.index.group.unique()):
                    i = (S.index.group == c).to_numpy(); n = S.index[i].groupby('season').place.transform('size').to_numpy(); q[c] = line(np.bincount(S.at[i], x[i] / n, len(S.years)), S.years, combined)
    J['over a harvest sale, by harvest'] = {str(g): {w: {int(s): float(v) for s, v in zip(S.years, S.annual(U[w, g]))} for w in ways} for g in (2, 4)}
    lagm = S.lagged('median', 2)[1]; J['median a month before the sale'] = {n: {'money': line(S.annual(100 * (lagm - v)), S.years, combined)} for n, v in {'harvest sale': np.ones(len(lagm)), 'best past month': parts['best past month']}.items()}
    # the precision of the spread
    m = S.q['raw'][:, :, 9:10]; J['spread'] = {}
    for c in SPREADS:
        X = S.waiting(m + c * (S.q['raw'] @ HUNDRED.T - m)); J['spread'][f'{c:g}'] = {str(g): line(S.annual(100 * util(S.monthly(X, g)[1], g) - U['median', g]), S.years, combined) for g in (1, 2, 4)}
    J['score of a normal distribution over its median, percent better'] = arithmetic()
    # how large the recent errors are in the harvest month, and what the discount rule takes off a price, by months of waiting
    h = [PAIR.index((0, j)) for j in range(1, 9)]; J['recent errors in the harvest month'] = {'standard deviation, percent': [100 * float((S.w * np.sqrt(S.s2[:, i])).sum()) for i in h],
                                                                                         'discount at gamma 4, percent': [100 * float((S.w * (1 - np.exp(-1.5 * S.s2[:, i]))).sum()) for i in h]}
    # a noise level for the gross difference
    X = S.waiting(S.z('recal', 2)); cost = (STORE * J0 / (1 + S.r[:, None]) ** (J0 / 12))[:, :, None]; X += cost; rng = np.random.default_rng(SEED); kd, vd = sold['recal', 2]; J['noise'] = {}
    for sd in NOISE:
        z = np.array([gross(S, *(lambda t: (t[0], kd, t[1], vd))(S.monthly(X * np.exp(sd * rng.standard_normal((len(kd), 8))[:, K0])[:, :, None] - cost, 2))) for _ in range(DRAWS)])
        J['noise'][f'{sd:g}'] = {'different, percent': float(z[:, 0].mean()), 'gross': float(z[:, 1].mean()), 'range': [float(z[:, 1].min()), float(z[:, 1].max())]}
    J['noise']['R - D'] = dict(zip(('different, percent', 'gross'), gross(S, sold['pr36', 2][0], kd, sold['pr36', 2][1], vd)))
    if 'pr24' in S.q:
        a, b = S.sales('pr24', 2), S.sales('pr60', 2); J['noise']['errors of 24 against 60 months'] = dict(zip(('different, percent', 'gross'), gross(S, a[0], b[0], a[1], b[1])))
    # the option to decide again
    J['option'] = {}
    for g in (2, 4):
        T = {w: S.option(w, g) for w in ('recal', 'pr36')}; J['option'][str(g)] = {'same month': {w: 100 * float(np.mean(T[w][0] == sold[w, g][0])) for w in T}}
        for lab, w in (('D - M', 'recal'), ('R - M', 'pr36')):
            J['option'][str(g)][lab] = {'utility': line(S.annual(100 * util(T[w][1], g) - U['median', g]), S.years, combined), 'money': line(S.annual(100 * (T[w][1] - sold['median', g][1])), S.years, combined)}
    J.update(third(S, sold, combined))
    J['plans that spread the sale'] = spread_sales(S, sold, combined); J['the crop as a part of wealth'] = part_of_wealth(S, sold, combined)
    J['every decision a month before the sale'] = earlier(S, sold, combined)
    rows = pd.concat([S.index[['group', 'place', 'season']].assign(gamma=g, way=w, k=sold[w, g][0], V=sold[w, g][1]) for (w, g) in sold], ignore_index=True)
    return J, rows


def best_past_month(value, seasons):
    """value: {(place, season): nine values}. For every season the month with the highest mean over the earlier harvests (places, then years)."""
    year = {s: np.mean([v for (_, t), v in value.items() if t == s], axis=0) for s in {t for _, t in value}}
    return {s: int(np.argmax(np.mean([year[t] for t in year if t < s], axis=0))) for s in seasons}


def pakistan():
    import deep_refits as DR
    import point_risk as PR
    import score_benchmark as SB
    F, price, pol, _, _ = DR.stored(); P = lambda s, m=5: pd.Period(f'{s}-{m:02d}', 'M')
    G = SB.add_ensemble(F); G = G[(G.model == 'ens') & (G.o >= P(2010, 1))].reset_index(drop=True); A = SB.recalibrate(G)
    E = G[G.unique_id.isin(DV.PRIMARY) & ~G.masked & G.y.notna()].copy(); E['e'] = E.y - E['q0.50']; E['t'] = [o + int(h) for o, h in zip(E.o, E.h)]

    def rows(m):
        d = A[(A.model == m) & A.unique_id.isin(DV.PRIMARY) & ~A.masked & A.y.notna()]
        d = d[np.array([2013 <= o.year <= 2025 and 4 <= o.month <= 12 and h <= 13 - o.month for o, h in zip(d.o, d.h)])].copy(); d[DV.QC] = d[DV.QC].round(5)
        return d.sort_values(['unique_id', 'o', 'h']).reset_index(drop=True)
    T = {'raw': rows('ens'), 'recal': rows('ens+R')}; windows = PR.WINDOWS; PR.WINDOWS = {'pr': None, 'pr36': 36, 'pr24': 24, 'pr60': 60}
    try:
        for w, (q, *_) in PR.pr_quantiles(E[['model', 'unique_id', 'o', 'h', 't', 'e']], T['raw']).items():
            d = T['raw'].copy(); d[DV.QC] = q; T[w] = d
    finally:
        PR.WINDOWS = windows
    var = {(h, o): float(np.var(E.e[(E.h == h) & (E.t <= o) & (E.o > o - 36)], ddof=1)) for h, o in {(int(h), o) for h, o in zip(T['raw'].h, T['raw'].o)}}
    Q = {w: {(u, o, int(h)): q for u, o, h, q in zip(d.unique_id, d.o, d.h, d[DV.QC].to_numpy())} for w, d in T.items()}
    cells = [(u, s) for s in range(2013, 2026) for u in sorted(DV.PRIMARY) if all((u, P(s) + k, j - k) in Q['raw'] for k, j in PAIR)]; assert len(cells) == 60
    R = np.array([[price[(u, P(s) + k)] / price[(u, P(s))] for k in range(9)] for u, s in cells]); r = np.array([float(pol[P(s)]) + CREDIT for _, s in cells])
    q = {w: np.array([[Q[w][(u, P(s) + k, j - k)] for k, j in PAIR] for u, s in cells]) for w in Q}; s2 = np.array([[var[(j - k, P(s) + k)] for k, j in PAIR] for u, s in cells])
    lag = {w: np.array([[Q[w][(u, P(s) + k - 1, j - k + 1)] for k, j in LAGGED] for u, s in cells]) for w in ('raw', 'recal', 'pr36', 'pr')}; ls2 = np.array([[var[(j - k + 1, P(s) + k - 1)] for k, j in LAGGED] for u, s in cells])
    past = {}
    for u in DV.PRIMARY:
        for s in range(2006, 2026):
            x = [price.get((u, P(s) + k)) for k in range(9)]
            if all(v is not None for v in x):
                past[(u, s)] = [DV.value(v / x[0], k, float(pol[P(s)]) + CREDIT, LOSS) for k, v in enumerate(x)]
    best = best_past_month(past, range(2013, 2026)); index = pd.DataFrame({'place': [u for u, _ in cells], 'group': 'wheat', 'season': [s for _, s in cells], 'first': [12 * s + 4 for _, s in cells]})
    return Study(index, R, r, q, s2, lag, ls2, np.array([best[s] for _, s in cells])), best


def show(J):
    f = lambda o: f"{o['mean']:+.2f} ({o.get('wide90', o['ci90'])[0]:+.2f} to {o.get('wide90', o['ci90'])[1]:+.2f})"
    for g, o in J['gamma'].items():
        print(f'gamma {g}'); [print(f"  {lab:8s} utility {f(o['utility'][lab])}   money {f(o['money'][lab])}   earlier {o['months'][lab]['earlier']}, later {o['months'][lab]['later']}") for lab in CONTRASTS]
        print('  over a harvest sale, utility:', {w: f(x['utility']) for w, x in o['over a harvest sale'].items() if w in ('median', 'recal', 'pr36', 'one number')} | {n: f(b['over a harvest sale']['utility']) for n, b in o['benchmarks'].items()})
        print('  sd and worst fifth:', {w: (round(t['sd'], 1), round(t['worst fifth'], 1)) for w, t in o['tails'].items()} | {n: (round(b['tails']['sd'], 1), round(b['tails']['worst fifth'], 1)) for n, b in o['benchmarks'].items()})
    print('one test over gamma:', {k: (round(v['p, average'], 4), round(v['p, largest'], 4)) for k, v in J['one test over gamma 1 to 5'].items()})
    for g, o in J['parts'].items():
        for lab, q in o.items():
            print(f'parts, gamma {g}, {lab}:', {k: f(v) for k, v in q.items() if k != 'by harvest'}, 'left out:', q['without the harvest farthest from the mean']['harvest left out'], 'without two', [round(x, 2) for x in J['gamma'][g]['utility'][lab]['without two harvests']])
    print('median a month before the sale over:', {k: f(v['money']) for k, v in J['median a month before the sale'].items()})
    print('spread:', {c: {g: f"{x['mean']:+.2f}" for g, x in o.items()} for c, o in J['spread'].items()}); print('normal score gains:', {k: round(v, 1) for k, v in J['score of a normal distribution over its median, percent better'].items()})
    print('noise:', {k: (round(v['different, percent'], 1), round(v['gross'], 2)) for k, v in J['noise'].items()})
    print('recent errors in the harvest month:', {k: [round(x, 1) for x in v] for k, v in J['recent errors in the harvest month'].items()})
    for g in ('2', '4'):
        print(f'plans that spread the sale, gamma {g} (over a harvest sale; D, A and R over the plan):'); [print(f"  {n:46s} {f(q['over a harvest sale']['utility'])}   {f(q['recal over it']['utility'])}   {f(q['pr over it']['utility'])}   {f(q['pr36 over it']['utility'])}") for n, q in J['plans that spread the sale'][g].items()]
    print('the crop as a part of wealth, D - M:', {f"{r}, {s}": f(o['D - M']) for r, q in J['the crop as a part of wealth'].items() for s, o in q.items()})
    for g in ('2', '4'):
        o = J['every decision a month before the sale'][g]; print(f'a month before the sale, gamma {g}, over a harvest sale (change):', {w: f(x['utility']) + ' ' + f(x['change']) for w, x in o['over a harvest sale'].items()}); print('   between the ways (change):', {k: f(x['utility']) + ' ' + f(x['change']) for k, x in o['between the ways'].items()})
    print('over a harvest sale in the harvest that matters most at gamma 4:', {w: round(J['over a harvest sale, by harvest']['4'][w][J['D - M without the harvest that matters most at gamma 4']['harvest']], 2) for w in ('median', 'recal', 'pr36', 'pr', 'one number')})
    x = J['advice of gamma 4 minus advice of gamma 2, valued at 4']; print('advice of gamma 4 minus advice of gamma 2, valued at 4:', f(x), 'without', x['without the harvest farthest from the mean']['harvest left out'], f(x['without the harvest farthest from the mean']))
    print('option:', {g: {k: (v if k == 'same month' else f(v['utility'])) for k, v in o.items()} for g, o in J['option'].items()})


def main():
    S, best = pakistan(); J, rows = analyse(S, combined=False); J['best past month'] = {str(k): v for k, v in best.items()}
    W = pd.read_csv(RESULTS + 'point_risk_rows.csv.gz'); W = W[W.rule == 'B']; names = {'median': ('ens+R', 'point'), 'recal': ('ens+R', 'prob'), 'raw': ('ens', 'prob'), 'pr36': ('ens~pr36', 'prob'), 'pr': ('ens~pr', 'prob')}
    for w, (m, form) in names.items():
        for g in (1, 2, 4):
            a = W[(W.model == m) & (W.form == form) & (W.gamma == g)].set_index(['unique_id', 'season']).sort_index(); b = rows[(rows.way == w) & (rows.gamma == g)].set_index(['place', 'season']).sort_index()
            assert len(a) == len(b) == 60 and (a.k.to_numpy() == b.k.to_numpy()).all() and np.abs(a.V.to_numpy() - b.V.to_numpy()).max() < 2e-8, (w, g)
    rows.to_csv(RESULTS + 'utility_value_sales.csv', index=False, float_format='%.8f'); json.dump(J, open(RESULTS + 'utility_value.json', 'w'), indent=1); show(J)
    print('the sales at gamma 1, 2 and 4 are those of point_risk.py')


if __name__ == '__main__':
    main()
