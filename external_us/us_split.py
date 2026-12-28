"""
Exploratory (added in v1.33; defined in docs/analysis_spec_v1.33.md before it was run; a review had already shown the main numbers): the gain of the probabilistic forecast in the U.S.
test split into diversification, the size of the risk and the shape of the distribution. Not one of the 21 registered files; the registered test, its margin and its reading are not touched, and
the test is not run again.

The definitions and the functions are in code/value_split.py. The forecasts, the recalibration factors and the past errors come from the stored average of the seven models, read by the second
program (check_us.py) as in us_utility.py; the sales with one date are those of the registered run where it has them. Averages are taken as in the test: the states of a crop, then the three crops,
then the 42 harvests; the intervals are the combined ones of the protocol.
Outputs: results/us_split.json, results/us_split_sales.csv.gz
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import check_us as CU  # noqa: E402
import us_utility as UU  # noqa: E402
import value_split as VS  # noqa: E402
from us_config import CROPS  # noqa: E402


def errors():
    """Forecast errors of the ensemble's median by crop, state, month of issue (from 1984) and months ahead."""
    E = {}
    for name in CROPS:
        C = CU.Crop(name)
        for (u, o, h), q in C.Q.items():
            if o >= 12 * 1984 and h <= 9 and (y := C.outcome(u, o, h)) is not None:
                E.setdefault(h, {})[(name, u, o)] = y - q[9]
    return E


def main():
    S = UU.study(); assert len(S.r) == 1768 and len(S.years) == 42
    UU.registered(S); E = errors()
    corr = {1: 1.0, **{h: float(np.corrcoef(*np.array([(E[1][k], e) for k, e in E[h].items() if k in E[1]]).T)[0, 1]) for h in range(2, 10)}}
    var = {h: float(np.mean([np.var([e for k, e in E[h].items() if k[0] == c], ddof=1) for c in CROPS])) for h in range(1, 9)}
    J, rows = VS.analyse(S, corr, combined=True); J['risk as interest'] = VS.interest(S, var); J['storage cost doubled'] = VS.dearer(S, combined=True)
    J['correlation of the yearly information between crops, gamma 4'] = {}
    d = {c: [] for c in CROPS}; W = rows[(rows.before == 0)]; D = W[(W.way == 'recal') & (W.gamma == 4)].set_index(['group', 'place', 'season']).V; M = W[W.way == 'median'].set_index(['group', 'place', 'season']).V
    x = (100 * (VS.UV.util(D, 4) - VS.UV.util(0.5 + 0.5 * M, 4))).groupby(level=['season', 'group']).mean().unstack('group')
    J['correlation of the yearly information between crops, gamma 4'] = {f'{a} and {b}': float(x[a].corr(x[b])) for a, b in (('wheat', 'corn'), ('wheat', 'soybeans'), ('corn', 'soybeans'))}
    rows.to_csv(os.path.join(RES, 'us_split_sales.csv.gz'), index=False, float_format='%.8f', compression={'method': 'gzip', 'mtime': 0}); json.dump(J, open(os.path.join(RES, 'us_split.json'), 'w'), indent=1); VS.show(J)
    print('information, correlation between crops:', {k: round(v, 2) for k, v in J['correlation of the yearly information between crops, gamma 4'].items()})


if __name__ == '__main__':
    main()
