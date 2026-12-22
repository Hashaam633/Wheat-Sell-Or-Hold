"""
Safety-first rule with a log of every monthly decision (added in v1.22; used by safety_first_audit.py for Pakistan and by
external_us/us_test.py for U.S. wheat).

decide_sf_log is safety_first.decide_sf with two additions. Each month it records how many options were safe (chance of a sale
below the reference price of at most alpha) and whether the fallback was needed. And it offers two fallbacks that every way of
giving advice shares, because they do not use the spread of the forecast:
  'roy'     the paper's main setting: the option with the lowest chance of a shortfall (ties: highest expected value)
  'mean'    the option with the highest expected value under that way's own forecast
  'median'  the option with the highest net value at the median forecast (the same for all ways that share a median)
  'sell'    sell at once
"""
import numpy as np

from decisions_v3 import value


def decide_sf_log(R, DIST, MED, r, lam, form, b, alpha, fallback='roy', kbar=8):
    """DIST[form][km]: price-ratio draws (rows = horizons); MED[km]: the median price ratios, one column. Returns V, k, log."""
    log = []
    for km in range(0, kbar):
        v0 = float(np.maximum(value(R[km], km, r, lam), 1e-6))
        opts = [(1.0 if v0 < b else 0.0, v0, 0, v0)]                 # (chance of a shortfall, expected value, wait, value at the median)
        for h in range(1, kbar - km + 1):
            V = np.maximum(value(R[km] * DIST[form][km][h - 1], km + h, r, lam), 1e-6)
            vm = float(value(R[km] * MED[km][h - 1, 0], km + h, r, lam))
            opts.append((float((V < b).mean()), float(V.mean()), h, vm))
        safe = [o for o in opts if o[0] <= alpha + 1e-12]
        rank = 1
        if safe:
            cands = safe
        elif fallback == 'roy':
            pmin = min(o[0] for o in opts); cands = [o for o in opts if o[0] <= pmin + 1e-12]
        elif fallback == 'mean':
            cands = opts
        elif fallback == 'median':
            cands, rank = opts, 3
        elif fallback == 'sell':
            cands = opts[:1]
        else:
            raise ValueError(fallback)
        best_wait = max((o[rank] for o in cands if o[2] > 0), default=-np.inf)
        sell = any(o[2] == 0 for o in cands) and v0 >= best_wait
        log.append(dict(km=km, n_options=len(opts), n_safe=len(safe), now_safe=opts[0][0] <= alpha + 1e-12, fallback=not safe,
                        p_now=opts[0][0], p_min=min(o[0] for o in opts), sell=bool(sell)))
        if sell:
            return value(R[km], km, r, lam), km, log
    return value(R[kbar], kbar, r, lam), kbar, log
