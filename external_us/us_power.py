"""
Planning calculation for the U.S. test (no U.S. data): how often would the registered decision rule reach each reading?

Each simulated study has 42 harvest years. A crop's difference (recent errors minus the model distribution, rule B, gamma 2) is
drawn from the 13 season differences that the same seven-model ensemble gives in Pakistan (bridge_pakistan.py), re-centered so that
the true mean is known; the three crops of a year share one draw with probability 'shared' and draw separately otherwise; the
yearly number is their average. The rule of us_test.py is then applied: a statement needs both the sign-flip test (here 1,999 random
patterns) and the studentized bootstrap (here 999 draws). U.S. differences may vary more or less than Pakistani ones, so the
calculation is repeated with half and with 1.5 times the spread. The rows with a true mean of -1 and +1 show the error rates of
'not worse' and 'equivalent' at the margin. case_1 to case_7: share of the studies in each row of the table in Section 6 of the protocol.
Output: printed table and external_us/results/us_power.json
"""
import json
import os

import numpy as np
import pandas as pd

from us_config import HERE, MARGIN, SEASONS, SEED
import paired_tests as PT
from us_test import case


def main(n_sim=2000, n_flips=1999, n_boot=999):
    B = json.load(open(os.path.join(HERE, 'results', 'bridge_pakistan.json')))['seven price-only models']['pr36 - recal']['mean']
    x = np.array(list(B['by_season'].values()))
    n = SEASONS[1] - SEASONS[0] + 1; rng = np.random.default_rng(SEED); S = PT.flips(n, n_flips, SEED).astype(np.float32)
    out = {'pakistan': {'mean': float(x.mean()), 'sd': float(x.std(ddof=1)), 'n': len(x), 'zero_seasons': int((np.abs(x) < 1e-9).sum())}, 'n_years': n, 'margin': MARGIN, 'rows': []}

    def lower(e):
        """For every simulated study: the smaller of the two 95 percent lower bounds of its mean (sign flip, studentized bootstrap)."""
        A = (1 - S) / 2; k = A.sum(1); A, k = A[k > 0], k[k > 0]; K = int(np.floor(0.05 * len(S))) - (len(S) - len(A)) + 1
        flip = np.sort((e.astype(np.float32) @ A.T) / k, axis=1)[:, K - 1]; m, se = e.mean(1), e.std(1, ddof=1) / n ** 0.5; b = np.empty(len(e))
        for i, z in enumerate(e):
            w = z[rng.integers(0, n, (n_boot, n))]; b[i] = m[i] - np.quantile((w.mean(1) - m[i]) / (w.std(1, ddof=1) / n ** 0.5 + 1e-12), 0.95) * se[i]
        return np.minimum(flip, b)
    for crops, shared in ((1, 1.0), (3, 0.5), (3, 0.0)):
        for scale in (0.5, 1.0, 1.5):
            base = scale * (x - x.mean())
            own, common = base[rng.integers(0, len(x), (n_sim, n, crops))], base[rng.integers(0, len(x), (n_sim, n, 1))]
            e = np.where(rng.random((n_sim, n, 1)) < shared, common, own).mean(2); lo, hi = lower(e), -lower(-e)
            for mu in (-1, 0, 1, 2):
                ni, sup, up = lo + mu > -MARGIN, lo + mu > 0, hi + mu < MARGIN
                c = np.array([case(a, b) for a, b in zip(lo + mu, hi + mu)])
                out['rows'].append(dict(crops=crops, shared=shared, spread=scale, sd_of_yearly_number=float(e.std()), half_width=float(((hi - lo) / 2).mean()), true_mean=mu,
                                        not_worse=float(ni.mean()), better=float(sup.mean()), equivalent=float((ni & up).mean()), **{f'case_{j}': float((c == j).mean()) for j in range(1, 8)}))
    print(json.dumps(out['pakistan'])); print(pd.DataFrame(out['rows']).round(3).to_string(index=False))
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, 'results', 'us_power.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
