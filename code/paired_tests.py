"""
Season-level paired comparisons (added in v1.22; used by risk_pair.py for Pakistan and by external_us/ for U.S. wheat).

x is one number per season: the difference between two kinds of advice, averaged over the markets of that season. The test
compares the mean of x with the means obtained after changing the signs of whole seasons. It is exact when the joint
distribution of the differences does not change if any set of seasons changes sign (joint sign invariance; Hemerik and Goeman,
2018); equal chances of a positive and a negative value season by season are not enough. All 2^n sign patterns are used up to
n = 20; beyond that, the identity and n_flips random patterns with a fixed seed.
"""
import itertools

import numpy as np

TOL = 1e-9


def flips(n, n_flips=99999, seed=2026):
    if n <= 20:
        return np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.choice([-1.0, 1.0], size=(n_flips, n))])


def p_greater(x, delta=0.0, S=None):
    """One-sided p-value for a mean above delta."""
    z = np.asarray(x, float) - delta
    S = flips(len(z)) if S is None else S
    return float(((S @ z) >= z.sum() - TOL).mean())


def ci(x, level=0.90, S=None):
    """Interval from inverting the two one-sided tests at a = (1 - level) / 2 each: the shifts that neither test rejects. For a
    pattern that flips the seasons in a set A, the flipped mean of x - delta reaches the observed one exactly when delta is at or
    above the mean of x over A, so p(delta) = (patterns without a flip + sets with mean(x over A) <= delta) / patterns and the
    bounds are order statistics of these means (as in decisions_v3.signflip_ci)."""
    x = np.asarray(x, float); S = flips(len(x)) if S is None else S
    A = (1.0 - S) / 2; n = A.sum(1); keep = n > 0
    m = np.sort((A[keep] @ x) / n[keep])
    K = int(np.floor((1 - level) / 2 * len(S) + 1e-9)) - int((~keep).sum()) + 1
    return (float(m[K - 1]), float(m[-K])) if K >= 1 else (-np.inf, np.inf)


def tost(x, margin, S=None):
    """Two one-sided tests of equivalence: p-value for the mean lying inside (-margin, +margin), and its two parts."""
    x = np.asarray(x, float); S = flips(len(x)) if S is None else S
    above, below = p_greater(x, -margin, S), p_greater(-x, -margin, S)
    return {'p': max(above, below), 'p_above_minus_margin': above, 'p_below_plus_margin': below}


def block_ci(x, level=0.90, block=3, n=9999, seed=2026):
    """Percentile interval from a circular block bootstrap over seasons (allows for links between neighboring seasons)."""
    x = np.asarray(x, float); m = len(x); rng = np.random.default_rng(seed)
    k = int(np.ceil(m / block))
    st = rng.integers(0, m, size=(n, k))
    idx = ((st[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    q = np.percentile(x[idx].mean(1), [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(q[0]), float(q[1])


def boot_t(x, n=9999, seed=2026):
    """Studentized bootstrap over seasons: draws of (mean* - mean) / se*. Its intervals allow for skewed differences, for which the
    sign-flip test can reject too often on one side."""
    x = np.asarray(x, float); m = len(x); rng = np.random.default_rng(seed)
    b = x[rng.integers(0, m, size=(n, m))]; se = b.std(1, ddof=1) / m ** 0.5
    return np.divide(b.mean(1) - x.mean(), se, out=np.zeros(n), where=se > 1e-12)


def boot_t_ci(x, level=0.90, t=None):
    x = np.asarray(x, float); t = boot_t(x) if t is None else t; se = x.std(ddof=1) / len(x) ** 0.5
    q = np.quantile(t, [(1 - level) / 2, (1 + level) / 2]); return float(x.mean() - q[1] * se), float(x.mean() - q[0] * se)


def boot_t_p(x, delta=0.0, t=None):
    """One-sided p-value for a mean above delta from the studentized bootstrap."""
    x = np.asarray(x, float); t = boot_t(x) if t is None else t; se = x.std(ddof=1) / len(x) ** 0.5
    if se < 1e-12:
        return 0.0 if x.mean() > delta + TOL else 1.0
    return float((1 + (t >= (x.mean() - delta) / se).sum()) / (1 + len(t)))


def leave_out(x, labels, k=1):
    """Means after leaving out every set of k seasons: smallest, largest, share above zero."""
    x = np.asarray(x, float); n = len(x)
    m = {tuple(labels[i] for i in c): float(np.delete(x, c).mean()) for c in itertools.combinations(range(n), k)}
    v = np.array(list(m.values()))
    return {'min': float(v.min()), 'max': float(v.max()), 'n': len(v), 'n_positive': int((v > TOL).sum()),
            'without': {'+'.join(map(str, a)): b for a, b in m.items()} if k == 1 else None}


def holm(p):
    """Holm-adjusted p-values for a dict of p-values."""
    order = sorted(p, key=p.get); out, run = {}, 0.0
    for i, a in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[a])); out[a] = run
    return out


def describe(x, labels, margin=None, level=0.90, both=False):
    """Everything reported about one comparison. both=True adds the studentized bootstrap and the wider of the two intervals at each
    end ('wide90'); the U.S. test reads its results from that one."""
    x = np.asarray(x, float); S = flips(len(x))
    lo, hi = ci(x, level, S)
    o = {'mean': float(x.mean()), 'median': float(np.median(x)), 'sd': float(x.std(ddof=1)), 'n': len(x), 'ci90': [lo, hi],
         'p_greater': p_greater(x, 0.0, S), 'p_less': p_greater(-x, 0.0, S),
         'positive': int((x > TOL).sum()), 'negative': int((x < -TOL).sum()), 'zero': int((np.abs(x) <= TOL).sum()),
         'by_season': {str(a): float(b) for a, b in zip(labels, x)}, 'leave_one_out': leave_out(x, labels, 1)}
    if margin is not None:
        o['equivalence'] = tost(x, margin, S)
    if both:
        t = boot_t(x); b = boot_t_ci(x, level, t); o['boot_t90'] = list(b); o['wide90'] = [min(lo, b[0]), max(hi, b[1])]
        d = 0.0 if margin is None else margin
        o['p_both'] = {'above_zero': max(o['p_greater'], boot_t_p(x, 0.0, t)), 'below_zero': max(o['p_less'], boot_t_p(-x, 0.0, boot_t(-x)))}
        if margin is not None:
            o['p_both'].update(above_minus_margin=max(p_greater(x, -d, S), boot_t_p(x, -d, t)), below_plus_margin=max(p_greater(-x, -d, S), boot_t_p(-x, -d, boot_t(-x))))
    return o
