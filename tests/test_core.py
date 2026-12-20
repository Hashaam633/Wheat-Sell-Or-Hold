"""
Unit tests of the decision and scoring core (added in v1.18). Run from the repository root:  python -m pytest -q tests
The look-ahead audit on the real data is code/mutation_test.py and code/leakage_test.py; the floor mixture is tested in
code/test_mix_floor.py.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import decisions_v3 as DV                      # noqa: E402
import score_benchmark as SB                   # noqa: E402
from paths import RESULTS                      # noqa: E402

rng = np.random.default_rng(7)


def test_stored_decision_quantiles_are_sorted():
    D = pd.read_csv(RESULTS + 'decision_quantiles.csv.gz')
    Q = D[DV.QC].to_numpy()
    assert np.all(np.diff(Q, axis=1) >= -1e-9)


def test_to100_is_monotone_and_matches_linear_interpolation():
    for _ in range(200):
        q = np.sort(rng.normal(0, 0.2, 19))
        z = DV.to100(q)[0]
        assert np.all(np.diff(z) >= -1e-12)
        inside = (DV.TAU >= 0.05) & (DV.TAU <= 0.95)
        assert np.allclose(z[inside], np.interp(DV.TAU[inside], DV.QL, q))
        assert np.all(np.exp(z) > 0)                         # tails are extended in log terms, so prices stay positive


@pytest.mark.parametrize('g', DV.GAMMAS)
def test_crra_inverse_and_certainty_equivalent(g):
    x = rng.uniform(0.5, 2.0, 1000)
    assert np.allclose(DV.u_inv(DV.u(x, g), g), x)
    c = np.full(50, 1.37)
    assert np.isclose(DV.u_inv(DV.u(c, g).mean(), g), 1.37)  # a sure amount is its own certainty equivalent
    ce = DV.u_inv(DV.u(x, g).mean(), g)
    assert ce <= x.mean() + 1e-12 if g > 0 else np.isclose(ce, x.mean())


def test_crra_limit_at_gamma_one():
    x = rng.uniform(0.5, 2.0, 1000)
    ce1 = DV.u_inv(DV.u(x, 1).mean(), 1)
    ce_near = DV.u_inv(DV.u(x, 1 + 1e-6).mean(), 1 + 1e-6)
    assert abs(ce1 - ce_near) < 1e-5


def test_signflip_exact():
    assert DV.signflip_p(np.ones(13)) == 1 / 2 ** 13
    assert DV.signflip_p(np.zeros(13)) == 1.0
    for _ in range(20):
        x = rng.normal(0.2, 1, 6)
        slow = np.mean([np.mean(np.array(sg) * x) >= x.mean() - 1e-12 for sg in itertools.product([-1, 1], repeat=6)])
        assert DV.signflip_p(x) == slow
        lo, hi = DV.signflip_ci(x, 0.90)
        assert lo <= x.mean() <= hi
        assert (lo > 0) == (DV.signflip_p(x) <= 0.05 + 1e-12)


def test_storage_accounting():
    R, r, lam = 1.2, 0.18, 0.003
    assert DV.value(R, 0, r, lam) == R                        # selling now: no loss, storage cost or interest
    assert np.isclose(DV.value(R, 12, 0.0, 0.0), R - 12 * DV.C_STORE)
    assert np.isclose(DV.value(R, 12, r, 0.0), (R - 12 * DV.C_STORE) / (1 + r))
    assert np.isclose(DV.value(R, 3, 0.0, lam), R * (1 - lam) ** 3 - 3 * DV.C_STORE)


def test_rule_b_with_perfect_foresight_reaches_the_oracle():
    for _ in range(100):
        R = np.concatenate([[1.0], np.exp(np.cumsum(rng.normal(0, 0.06, 8)))])
        F = {km: np.log(R[km + 1:] / R[km])[:, None] for km in range(8)}     # the median equals the realised future ratio
        DIST = {'point': {km: np.exp(F[km]) for km in F}}
        V, k = DV.decide(R, DIST, 0, 0.15, 0.003, 'point', 'B', 8)
        orc = max(DV.value(R[kk], kk, 0.15, 0.003) for kk in range(9))
        assert np.isclose(V, orc)


def test_recalibration_uses_only_outcomes_known_at_the_origin():
    orgs = pd.period_range('2010-01', '2016-12', freq='M')
    rows = [(o, h) for o in orgs for h in range(1, 13)]
    F = pd.DataFrame(rows, columns=['o', 'h'])
    F['model'] = 'x'; F['unique_id'] = 'u'; F['masked'] = False
    base = np.sort(rng.normal(0, 0.1, (len(F), 19)), axis=1); F[SB.QC] = base
    F['y'] = rng.normal(0, 0.15, len(F))
    cut = pd.Period('2014-06', 'M')
    tgt = np.array([o + int(h) for o, h in zip(F.o, F.h)])
    G = F.copy(); G.loc[tgt > cut, 'y'] = rng.normal(5, 3, int((tgt > cut).sum()))
    a = SB.recalibrate(F); b = SB.recalibrate(G)
    a = a[(a.model == 'x+R') & (a.o <= cut)]; b = b[(b.model == 'x+R') & (b.o <= cut)]
    assert np.array_equal(a[SB.QC].to_numpy(), b[SB.QC].to_numpy())
    later = SB.recalibrate(F); later2 = SB.recalibrate(G)
    assert not np.array_equal(later[later.model == 'x+R'][SB.QC].to_numpy(), later2[later2.model == 'x+R'][SB.QC].to_numpy())


def test_point_form_uses_the_median():
    q = np.sort(rng.normal(0, 0.1, (3, 19)), axis=1)
    assert np.array_equal(np.exp(q[:, 9:10]), np.exp(q[:, [DV.QC.index('q0.50')]]))
