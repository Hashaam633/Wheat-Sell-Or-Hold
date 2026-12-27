"""
Exploratory (added in v1.33; defined in docs/analysis_spec_v1.33.md before it was run; a review had already shown the main numbers): what part of the gain of a
probabilistic forecast is plain diversification, what part comes from knowing the size of the risk, and what does the shape of the distribution add?

Five farmers have the same median forecast and the same risk aversion:
  M  follows the median with the whole crop, one sale
  H  sells half at harvest and follows the median with the other half
  Z  sells in parts (rule P of partial_sales_v3.py) and knows, besides the median, only the variance of the forecast's own errors of the last 36 months at every waiting time
  N  sells in parts and knows, besides the median, the variance of the recalibrated distribution: a normal distribution of the same size
  D  sells in parts and knows the recalibrated distribution
  total D - M = diversification H - M + magnitude N - H + shape D - N;   information D - H = magnitude + shape
  next to it: the magnitude from past errors alone, Z - H, and what the distribution adds to it, D - Z
Unit: the sure amount with the same mean utility over all harvests, in percent of the harvest price. The interval belongs to the yearly contributions c + c^gamma (U - mean U).
Two times of decision: in the month of the sale, and a month before it (then the prices of this month and of a later month are linked as in a random walk).
Also: a farmer who believes in another size of the risk, other descriptions of risk, the best fixed share with hindsight, single harvests, periods and crops, dearer storage, sales in quarters, the swing of average revenue between
harvests, one message for everybody, risk as interest, and what the distribution promises next to what followed.
The functions are also used by external_us/us_split.py. Nothing is fitted and no price is downloaded.
Outputs: results/value_split.json, results/value_split_sales.csv
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

import decisions_v3 as DV
import utility_value as UV
from paths import RESULTS

GAMMAS, GRID, HALF, SHARES = UV.GAMMAS, np.linspace(0, 1, 11), 0.5, np.linspace(0, 1, 21)
CUT = float(norm.ppf(DV.TAU[-1])); LEVEL = norm.ppf(DV.TAU)                      # the hundred levels of the paper as standard normal numbers
SIDE = 35; EQUAL = norm.ppf((np.arange(SIDE) + 0.5) / SIDE)                      # two independent steps, 35 x 35 equally likely pairs
PARTS = {'total': ('D', 'M'), 'diversification': ('H', 'M'), 'magnitude': ('N', 'H'), 'shape': ('D', 'N'), 'magnitude from past errors': ('Z', 'H'), 'distribution over past errors': ('D', 'Z'), 'information': ('D', 'H')}
WAYS = {'recal': 'D', 'own size': 'N', 'size': 'Z'}                              # the farmers who sell in parts
OTHER = {'as issued': 'raw', 'recent errors': 'pr36', 'all past errors': 'pr'}
WALK = {h: h ** -0.5 for h in range(1, 10)}
FACTORS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3)                                # the size of the risk that a farmer believes in, divided by the size that the recalibrated distribution shows
TOL, SWAPS, SAMPLES = 1e-12, 100000, 40000


def fast(v, g):
    """The utility of the paper for whole numbers gamma, by multiplication."""
    v = np.maximum(v, 1e-6)
    if g == 1:
        return np.log(v)
    t = 1.0 / v; p = t.copy()
    for _ in range(g - 2):
        p *= t
    return (p - 1.0) / (1 - g)


def spread(q):
    """Size of the risk: the standard deviation of a distribution given by its nineteen quantiles."""
    return (q @ UV.HUNDRED.T).std(-1, keepdims=True) / LEVEL.std()


def typical(S, before):
    """A size that does not follow the forecasts: the root of the mean variance of all earlier harvests of the same crop, for each pair of months (first harvest: its own mean)."""
    q = S.lag['recal'] if before else S.q['recal']; v = spread(q) ** 2; c, y, out = S.index.group.to_numpy(), S.index.season.to_numpy(), np.zeros_like(v)
    for a in np.unique(c):
        for b in np.unique(y[c == a]):
            old = (c == a) & (y < b); here = (c == a) & (y == b); out[here] = v[old if old.any() else here].mean(0)
    return np.sqrt(out)


def z_same(S, way):
    """Log price changes from month k to month j at a hundred equally likely levels. A pair (size, factor) is a normal distribution with another size."""
    m = S.q['raw'][:, :, 9:10]
    if way == 'size':
        return m + np.sqrt(S.s2)[:, :, None] * LEVEL
    if way == 'own size':
        return m + spread(S.q['recal']) * LEVEL
    if isinstance(way, tuple):
        return m + way[1] * (typical(S, False) if way[0] == 'typical size' else spread(S.q['recal'])) * LEVEL
    return S.q[way] @ UV.HUNDRED.T


def z_before(S, way, k, link):
    """The same for a decision at the start of month k on the forecast of the month before: this month (n x 1,225) and the later months (n x months x 1,225), linked by link[h]."""
    a, b = (x.ravel() for x in np.meshgrid(EQUAL, EQUAL, indexing='ij')); out = []; same = typical(S, True) if isinstance(way, tuple) and way[0] == 'typical size' else None
    for j in range(k, 9):
        h, i = j - k + 1, UV.LAGGED.index((k, j)); c = 1.0 if h == 1 else link[h]; w = np.clip(c * a + np.sqrt(max(0.0, 1 - c * c)) * b, -CUT, CUT)
        q = S.lag['raw' if way == 'size' else 'recal' if way == 'own size' or isinstance(way, tuple) else way][:, i]
        if way == 'size':
            out.append(q[:, 9:10] + np.sqrt(S.lag_s2[:, i])[:, None] * w)
        elif way == 'own size':
            out.append(S.lag['raw'][:, i, 9:10] + spread(q) * w)
        elif isinstance(way, tuple):
            out.append(S.lag['raw'][:, i, 9:10] + way[1] * (spread(q) if same is None else same[:, i]) * w)
        else:
            out.append(q @ UV.levels(norm.cdf(w)).T)
    return out[0], np.stack(out[1:], axis=1)


def choose(A, w, now, later, g, lots):
    """The share of the remaining grain to sell now: expected utility of the banked money, this share and the best single later month for the rest; ties go to the larger share."""
    n = len(A); share = np.ones(n); A, W = A[:, None], w[:, None]; now = now if now.ndim == 2 else now[:, None]; best = fast(A + W * now, g).mean(1)
    if lots is None:
        grids = [(slice(None), GRID)]
    else:
        left = np.rint(w * lots).astype(int); grids = [(np.where(left == m)[0], np.arange(m + 1) / m) for m in range(1, lots + 1)]
    for rows, grid in grids:
        if not isinstance(rows, slice) and not len(rows):
            continue
        a, ww, nn, ll, b, s = A[rows][:, :, None], W[rows][:, :, None], now[rows][:, None, :], later[rows], best[rows].copy(), share[rows].copy()
        for t in grid[::-1][1:]:
            e = fast(a + ww * (t * nn + (1 - t) * ll), g).mean(2).max(1); up = e > b + TOL; b[up], s[up] = e[up], t
        share[rows] = s
    return share


def in_parts(S, way, g, before=False, link=WALK, lots=None):
    """Rule P. Returns the value of the whole crop, the number of sales, the share sold in the harvest month and the mean storage time in months."""
    n = len(S.r); A, w, count, stored, first = np.zeros(n), np.ones(n), np.zeros(n, int), np.zeros(n), None; X = None if before else S.waiting(z_same(S, way))
    for k in range(8):
        if before:
            z0, zl = z_before(S, way, k, link); j = np.arange(k + 1, 9)[None, :, None]; disc = lambda m: (1 + S.r.reshape((-1,) + (1,) * (np.ndim(m) - 1))) ** (m / 12)
            if k == 0:                                                              # in prices of the month before the harvest; the storage cost is a share of the harvest price
                now = np.exp(z0); later = (np.exp(zl) * (1 - UV.LOSS) ** j - UV.STORE * j * now[:, None, :]) / disc(j)
            else:
                base = S.R[:, k - 1]; now = (base[:, None] * np.exp(z0) * (1 - UV.LOSS) ** k - UV.STORE * k) / (1 + S.r[:, None]) ** (k / 12); later = (base[:, None, None] * np.exp(zl) * (1 - UV.LOSS) ** j - UV.STORE * j) / disc(j)
        else:
            now, later = S.now[:, k], X[:, UV.K0 == k]
        open_ = w > 1e-9; share = np.zeros(n); share[open_] = choose(A[open_], w[open_], now[open_], later[open_], g, lots)
        sold = w * share; A += sold * S.now[:, k]; count += sold > 1e-9; stored += sold * k; w = np.where(w - sold > 1e-9, w - sold, 0.0); first = sold if first is None else first
    A += w * S.now[:, 8]; count += w > 1e-9; stored += 8 * w
    return A, count, first, stored


def contributions(U, g):
    """Yearly mean utilities as contributions to the sure amount, whose mean is the sure amount."""
    c = float(UV.inverse(U.mean(), g)); return c + c ** g * (U - U.mean())


def compare(S, a, b, g, combined):
    """Two streams of sales: the difference of the sure amounts and the difference in scaled utility, each with its interval."""
    U, V = S.annual(UV.util(a, g)), S.annual(UV.util(b, g))
    return {'sure': UV.line(100 * (contributions(U, g) - contributions(V, g)), S.years, combined), 'utility': UV.line(100 * (U - V), S.years, combined)}


def some(U, V, years, g, keep, combined):
    """The same for some of the harvests."""
    a, b = U[keep], V[keep]; return UV.line(100 * (contributions(a, g) - contributions(b, g)), years[keep], combined)


def by_group(S, a, b, g, combined):
    """The same for single crops."""
    o = {}
    for c in sorted(S.index.group.unique()):
        i = (S.index.group == c).to_numpy(); n = S.index[i].groupby('season').place.transform('size').to_numpy(); y = [np.bincount(S.at[i], UV.util(v[i], g) / n, len(S.years)) for v in (a, b)]
        o[c] = UV.line(100 * (contributions(y[0], g) - contributions(y[1], g)), S.years, combined)
    return o


def best_share(S, vm, g):
    """The fixed share on the median's advice (the rest sold at harvest) that was best with hindsight."""
    u = [float(S.annual(UV.util(1 - s + s * vm, g)).mean()) for s in SHARES]; return float(SHARES[int(np.argmax(np.round(u, 12)))])


def split(S, vm, sold, combined):
    """sold[way, gamma]: values of the sales in parts. The three parts, the test over all gammas, the best fixed share, periods, crops and the change per unit of gamma."""
    half = HALF + (1 - HALF) * vm; J = {'gamma': {}, 'one test over gamma 1 to 5': {}, 'change per unit of gamma': {}}; Y = {}
    for g in GAMMAS:
        V = {'M': vm, 'H': half, **{n: sold[w, g] for w, n in WAYS.items()}}; U = {k: S.annual(UV.util(v, g)) for k, v in V.items()}; Y[g] = U
        o = J['gamma'][str(g)] = {lab: compare(S, V[a], V[b], g, combined) for lab, (a, b) in PARTS.items()}
        assert abs(o['total']['sure']['mean'] - o['diversification']['sure']['mean'] - o['magnitude']['sure']['mean'] - o['shape']['sure']['mean']) < 1e-9
        s = best_share(S, vm, g); fixed = 1 - s + s * vm; o['best fixed share with hindsight'] = {'share': s, **{f'{n} over it': compare(S, V[w], fixed, g, combined) for n, w in (('D', 'D'), ('N', 'N'), ('Z', 'Z'), ('H', 'H'))}}
        one = np.ones(len(vm)); o['over a harvest sale'] = {n: compare(S, V[n], one, g, combined) for n in 'MHZND'}
        for lab, (a, b) in PARTS.items():
            d = U[a] - U[b]; i = int(np.argmax(np.abs(d - d.mean()))); keep = np.arange(len(d)) != i; o[lab]['without the harvest farthest from the mean'] = {'harvest left out': int(S.years[i]), **some(U[a], U[b], S.years, g, keep, combined)}
            if len(S.years) > 20:
                late = S.years >= 2005; o[lab]['1984 to 2004'], o[lab]['2005 to 2025'] = some(U[a], U[b], S.years, g, ~late, combined), some(U[a], U[b], S.years, g, late, combined)
                o[lab]['by crop'] = by_group(S, V[a], V[b], g, combined)
    x = np.array(GAMMAS) - np.mean(GAMMAS); x = x / (x @ x)
    for lab, (a, b) in PARTS.items():
        J['one test over gamma 1 to 5'][lab] = UV.joint(np.column_stack([100 * (Y[g][a] - Y[g][b]) for g in GAMMAS]))
        J['change per unit of gamma'][lab] = UV.line(100 * np.column_stack([contributions(Y[g][a], g) - contributions(Y[g][b], g) for g in GAMMAS]) @ x, S.years, combined)
    F = {g: 1 - J['gamma'][str(g)]['best fixed share with hindsight']['share'] * (1 - vm) for g in GAMMAS}
    for w, n in (('recal', 'D over the best fixed share'), ('own size', 'N over the best fixed share'), ('size', 'Z over the best fixed share')):
        J['one test over gamma 1 to 5'][n] = UV.joint(np.column_stack([S.annual(100 * (UV.util(sold[w, g], g) - UV.util(F[g], g))) for g in GAMMAS]))
    return J


def belief(S, median, right, g, before, combined):
    """Rule P for a farmer who believes in another size of the risk than the recalibrated distribution shows: its standard deviation times a factor, or a size that does not follow the forecasts.
    Size zero is the median's advice for the whole crop and factor one is the farmer N; the larger the size, the more is sold at harvest (never all of it: the median stays, so the mean grows with the size)."""
    k0, vm = median; half, one, o, level = HALF + (1 - HALF) * vm, np.ones(len(vm)), {}, {}
    for f in (*FACTORS, 'typical size'):
        v, first = (vm, (k0 == 0).astype(float)) if f == 0 else (right[0], right[2]) if f == 1 else in_parts(S, (f, 1) if f == 'typical size' else ('own size', f), g, before)[0:3:2]
        o[str(f)] = {'over H': compare(S, v, half, g, combined), 'minus the right size': compare(S, v, right[0], g, combined), 'over a harvest sale': compare(S, v, one, g, combined)['sure'], 'share sold in the harvest month, percent': 100 * float((S.w * first).sum())}
        level[f] = o[str(f)]['over a harvest sale']['mean']
    o['best factor'] = max(FACTORS, key=lambda f: level[f]); return o


def swing(S, ways, combined):
    """Average revenue over a sale at harvest: mean and standard deviation of the yearly numbers, and their ratio to the median's."""
    y = {k: S.annual(100 * (v - 1)) for k, v in ways.items()}; n = len(S.years); rng = np.random.default_rng(UV.SEED); i = rng.integers(0, n, (SAMPLES, n)); b = y['M']; o = {}
    W = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool) if n <= 13 else np.vstack([np.zeros(n, bool), rng.random((SWAPS - 1, n)) < 0.5]); sd = lambda x: x.std(axis=-1, ddof=1)
    for k, a in y.items():
        o[k] = {'mean': float(a.mean()), 'sd': float(sd(a)), 'eight worst harvests': float(np.sort(a)[:8].mean()), 'harvests below a harvest sale': int((a < -1e-9).sum())}
        if k != 'M':
            r = sd(a[i]) / np.maximum(sd(b[i]), 1e-12); a0, b0 = a - a.mean(), b - b.mean(); z = sd(np.where(W, b0, a0)) / sd(np.where(W, a0, b0))
            o[k] |= {'ratio': float(sd(a) / sd(b)), 'ratio90': [float(x) for x in np.percentile(r, (5, 95))], 'p': float((z <= sd(a) / sd(b) + 1e-12).mean()), 'minus the median': UV.line(a - b, S.years, combined)}
    return o


def promise(S, g):
    """Utility that the distribution expects to gain by its own advice in the first month in which its advice differs from the median's."""
    X, Xm = S.waiting(S.z('recal', g)), S.waiting(S.z('median', g))[:, :, 0]; e = UV.util(X, g).mean(2); n = len(S.r); out, done = np.zeros(n), np.zeros(n, bool)
    for k in range(8):
        c = UV.K0 == k; now = S.now[:, k]; un = UV.util(now, g); em, xm = e[:, c], Xm[:, c]; sm, sd = now >= xm.max(1), un >= em.max(1); new = ~done & (sm != sd)
        v = np.where(sd, un - em[np.arange(n), xm.argmax(1)], em.max(1) - un); out[new] = v[new]; done |= sm | sd
    return out


def interest(S, var):
    """Risk as interest: variance of the log forecast errors by months of waiting, a line through zero, and the yearly percentage points that one unit of gamma above 1 stands for."""
    h = np.arange(1, 9); v = np.array([var[i] for i in h]); b = float(h @ v / (h @ h)); return {'variance by months of waiting': v.tolist(), 'slope': b, 'points of yearly interest': 600 * b, 'R2': float(1 - ((v - b * h) ** 2).sum() / ((v - v.mean()) ** 2).sum())}


def analyse(S, corr, combined):
    """Everything of parts 2 to 4 of the specification for one country."""
    J, rows = {'cases': len(S.r), 'harvests': len(S.years), 'correlations of the forecast errors, one month and h months ahead': {str(h): corr[h] for h in range(2, 10)}}, []; ways = {}
    for time in ('in the month of the sale', 'a month before the sale'):
        before = time != 'in the month of the sale'; med = (S.lagged if before else S.sales)('median', 2); vm = med[1]; T = {(w, g): in_parts(S, w, g, before) for w in WAYS for g in GAMMAS}; sold = {k: t[0] for k, t in T.items()}
        o = J[time] = split(S, vm, sold, combined); half = HALF + (1 - HALF) * vm; one = {g: (S.lagged('recal', g) if before else S.sales('recal', g))[1] for g in GAMMAS}
        o['habits'] = {str(g): {w: {'sales a season': float((S.w * T[w, g][1]).sum()), 'share sold in the harvest month, percent': 100 * float((S.w * T[w, g][2]).sum()), 'months stored': float((S.w * T[w, g][3]).sum())} for w in WAYS} for g in GAMMAS}
        o['habits']['H'] = {'sales a season': 1 + float((S.w * (np.abs(vm - 1) > 1e-9)).sum())}
        o['one sale'] = {str(g): {'D over M': compare(S, one[g], vm, g, combined), 'D over H': compare(S, one[g], half, g, combined), 'D in parts over D with one sale': compare(S, sold['recal', g], one[g], g, combined)} for g in GAMMAS}
        x = np.array(GAMMAS) - np.mean(GAMMAS); x = x / (x @ x); o['change per unit of gamma']['D over M, one sale'] = UV.line(100 * np.column_stack([contributions(S.annual(UV.util(one[g], g)), g) - contributions(S.annual(UV.util(vm, g)), g) for g in GAMMAS]) @ x, S.years, combined)
        o['other descriptions'] = {}
        for name, w in OTHER.items():
            gs = (4,) if before else GAMMAS; t = {g: in_parts(S, w, g, before)[0] for g in gs}
            q = o['other descriptions'][name] = {str(g): {'over H': compare(S, t[g], half, g, combined), 'D over it': compare(S, sold['recal', g], t[g], g, combined)} for g in gs}
            if not before:
                q['one test over gamma 1 to 5, over H'] = UV.joint(np.column_stack([S.annual(100 * (UV.util(t[g], g) - UV.util(half, g))) for g in GAMMAS]))
        o['another size of the risk'] = {str(g): belief(S, med, T['own size', g], g, before, combined) for g in ((4,) if before else GAMMAS)}
        if before:
            for name, link in (("with the correlations of the forecast's own errors", corr), ('with a correlation of one', {h: 1.0 for h in range(1, 10)})):
                V = {'H': half, **{n: in_parts(S, w, 4, True, link)[0] for w, n in WAYS.items()}}; o[name] = {lab: compare(S, V[a], V[b], 4, combined) for lab, (a, b) in PARTS.items() if b != 'M'}
        else:
            o['sales only in quarters of the crop'] = {}
            for g in (4, 5):
                t = {n: in_parts(S, w, g, lots=4) for w, n in WAYS.items()}; V = {'H': half, **{n: x[0] for n, x in t.items()}}
                o['sales only in quarters of the crop'][str(g)] = {**{lab: compare(S, V[a], V[b], g, combined) for lab, (a, b) in PARTS.items() if b != 'M'}, 'sales a season': float((S.w * t['D'][1]).sum())}
        o['average revenue and its swing'] = {str(g): swing(S, {'M': vm, 'H': half, 'D, one sale': one[g], **{n: sold[w, g] for w, n in WAYS.items()}}, combined) for g in GAMMAS[1:]}
        f = {g: {'one sale': one[4], 'in parts': sold['recal', 4]} for g in GAMMAS}; o['advice for gamma 4 against advice for the own gamma'] = {str(g): {n: compare(S, v, one[g] if n == 'one sale' else sold['recal', g], g, combined) for n, v in f[g].items()} for g in GAMMAS}
        o['advice for gamma 4 over the median'] = {str(g): {n: compare(S, v, vm, g, combined) for n, v in f[g].items()} for g in GAMMAS}
        rows.append(S.index[['group', 'place', 'season']].assign(before=int(before), gamma=0, way='median', V=vm, sales=1)); rows += [S.index[['group', 'place', 'season']].assign(before=int(before), gamma=g, way=w, V=T[w, g][0], sales=T[w, g][1]) for w, g in T]
    P = {g: (S.annual(100 * promise(S, g)), S.annual(100 * (UV.util(S.sales('recal', g)[1], g) - UV.util(S.sales('median', g)[1], g)))) for g in GAMMAS}
    J['promise and delivery'] = {str(g): {'promised': UV.line(a, S.years, combined), 'delivered': UV.line(b, S.years, combined), 'difference': UV.line(b - a, S.years, combined)} for g, (a, b) in P.items()}
    return J, pd.concat(rows, ignore_index=True)


def dearer(S, combined, factor=2):
    """Storage cost doubled: the sales and the split again."""
    kept, now, known = UV.STORE, S.now, S.known; UV.STORE = factor * kept; S.known = {}
    try:
        S.now = np.column_stack([S.net(S.R[:, k], k) for k in range(9)]); vm = S.sales('median', 2)[1]; J = split(S, vm, {(w, g): in_parts(S, w, g)[0] for w in WAYS for g in GAMMAS}, combined)
    finally:
        UV.STORE, S.now, S.known = kept, now, known
    return {'gamma': {g: {lab: {'sure': o[lab]['sure'], 'utility': o[lab]['utility']} for lab in PARTS} for g, o in J['gamma'].items()}}


def show(J):
    f = lambda o: f"{o['mean']:+.2f} ({o.get('wide90', o['ci90'])[0]:+.2f} to {o.get('wide90', o['ci90'])[1]:+.2f})"
    for time in ('in the month of the sale', 'a month before the sale'):
        o = J[time]; print(time)
        for unit in ('sure', 'utility'):
            for g in GAMMAS:
                q = o['gamma'][str(g)]; print(f'  {unit:8s} gamma {g}: ' + ' | '.join(f'{lab} {f(q[lab][unit])}' for lab in PARTS) + f" | best share {q['best fixed share with hindsight']['share']:.2f}: D, N, Z over it " + ', '.join(f(q['best fixed share with hindsight'][f'{n} over it'][unit]) for n in 'DNZ'))
        print('  one test over gamma:', {k: (round(v['p, average'], 4), round(v['p, largest'], 4)) for k, v in o['one test over gamma 1 to 5'].items()}); print('  per unit of gamma:', {k: f(v) for k, v in o['change per unit of gamma'].items()})
        print('  over a harvest sale, gamma 4:', {k: f(v['sure']) for k, v in o['gamma']['4']['over a harvest sale'].items()}); print('  one sale, gamma 4:', {k: f(v['sure']) for k, v in o['one sale']['4'].items()})
        print('  other descriptions, gamma 4, over H:', {k: f(v['4']['over H']['sure']) for k, v in o['other descriptions'].items()}, 'D over it:', {k: f(v['4']['D over it']['sure']) for k, v in o['other descriptions'].items()})
        for g, q in o['another size of the risk'].items():
            print(f'  another size of the risk, gamma {g}, over H:', {n: f(v['over H']['sure']) for n, v in q.items() if n != 'best factor'}, '| best factor', q['best factor'])
        print('  without the farthest harvest, gamma 4:', {lab: (o['gamma']['4'][lab]['without the harvest farthest from the mean']['harvest left out'], f(o['gamma']['4'][lab]['without the harvest farthest from the mean'])) for lab in PARTS})
        print('  habits:', {g: {w: {n: round(x, 2) for n, x in v.items()} for w, v in q.items()} if g != 'H' else q for g, q in o['habits'].items()})
        for g in ('2', '4'):
            print(f'  revenue and swing, gamma {g}:', {k: (round(v['mean'], 2), round(v['sd'], 2), round(v.get('ratio', 1), 2), [round(x, 2) for x in v.get('ratio90', [])], round(v.get('p', 1), 4)) for k, v in o['average revenue and its swing'][g].items()})
        print('  advice for gamma 4 against the own:', {g: {n: round(v['sure']['mean'], 2) for n, v in q.items()} for g, q in o['advice for gamma 4 against advice for the own gamma'].items()})
    print('promise and delivery:', {g: (round(v['promised']['mean'], 2), f(v['delivered'])) for g, v in J['promise and delivery'].items()}); print('risk as interest:', {k: v for k, v in J['risk as interest'].items() if k != 'variance by months of waiting'})
    print('correlations:', {h: round(v, 2) for h, v in J['correlations of the forecast errors, one month and h months ahead'].items()}); print('storage cost doubled:', {g: {lab: f(o[lab]['sure']) for lab in PARTS} for g, o in J['storage cost doubled']['gamma'].items()})


def main():
    """Pakistan."""
    import deep_refits as DR
    import score_benchmark as SB
    S, _ = UV.pakistan(); F, *_ = DR.stored(); P = lambda s, m: pd.Period(f'{s}-{m:02d}', 'M'); G = SB.add_ensemble(F); G = G[(G.model == 'ens') & G.unique_id.isin(DV.PRIMARY) & ~G.masked & G.y.notna() & (G.o >= P(2013, 4))].copy(); G['e'] = G.y - G['q0.50']
    E = G.pivot(index=['unique_id', 'o'], columns='h', values='e'); corr = {1: 1.0, **{h: float(E[1].corr(E[h])) for h in range(2, 10)}}; var = {h: float(E[h].var(ddof=0)) for h in range(1, 9)}
    J, rows = analyse(S, corr, combined=False); J['risk as interest'] = interest(S, var); J['storage cost doubled'] = dearer(S, combined=False)
    W = pd.read_csv(RESULTS + 'partial_sales_rows.csv.gz'); W = W[(W.model == 'ens+R') & (W.form == 'prob')]
    for g in (1, 2, 4):
        a = W[(W.gamma == g) & W.unique_id.isin(DV.PRIMARY)].set_index(['unique_id', 'season']).V_partial.sort_index(); b = rows[(rows.before == 0) & (rows.way == 'recal') & (rows.gamma == g)].set_index(['place', 'season']).V.sort_index()
        assert len(a) == len(b) == 60 and np.abs(a.to_numpy() - b.to_numpy()).max() < 2e-8, g
    rows.to_csv(RESULTS + 'value_split_sales.csv', index=False, float_format='%.8f'); json.dump(J, open(RESULTS + 'value_split.json', 'w'), indent=1); show(J)
    print('the sales in parts at gamma 1, 2 and 4 are those of partial_sales_v3.py')


if __name__ == '__main__':
    main()
