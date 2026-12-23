"""
Tests of the U.S. test's code (external_us/) on made-up prices: the panel rules, the calendar, no look-ahead, and an independent
recomputation of one sale. Run from the repository root:  python -m pytest -q tests/test_us.py   (about two minutes)
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'external_us')); sys.path.insert(0, os.path.join(ROOT, 'code'))
import make_synthetic                          # noqa: E402
import paired_tests as PT                      # noqa: E402
import us_config as C                          # noqa: E402
import us_forecast as UF                       # noqa: E402
import us_panel                                # noqa: E402
import us_test as UT                           # noqa: E402


@pytest.fixture(scope='module')
def folder(tmp_path_factory):
    d = str(tmp_path_factory.mktemp('us')); make_synthetic.main(d, 5, 4); us_panel.main(d); return d


def test_panel_rules(folder):
    P = pd.read_csv(os.path.join(folder, 'us_panel.csv'))
    assert P.groupby('crop').state.nunique().to_dict() == {'corn': 3, 'soybeans': 3, 'wheat': 3}          # the state with a long gap is out
    g = P[P.imputed]
    assert len(g) == 6 and g.groupby('unique_id').size().eq(2).all()                                      # two withheld months in one state per crop
    for u, d in P.groupby('unique_id'):
        y, imp = d.y.to_numpy(), d.imputed.to_numpy()
        assert all(y[i] == y[i - 1] for i in np.flatnonzero(imp))                                          # carried forward, not interpolated


def test_calendar(folder):
    for crop, u, first in (('wheat', 'wheat_kansas', '-07'), ('wheat', 'wheat_montana', '-08'), ('corn', 'corn_ohio', '-12'), ('soybeans', 'soybeans_iowa', '-10')):
        N = UT.Panel(folder, crop); t = pd.Period('2001' + first, 'M')
        assert N.label(u, t) == pd.Period('2001-05', 'M') and N.label(u, t + 8) == pd.Period('2002-01', 'M')
        R = N.ratios(u, 2001); assert np.allclose(R, [N.actual[(u, t + k)] / N.actual[(u, t)] for k in range(9)])
        assert abs(N.reference(u, 2001) * N.actual[(u, t)] - np.mean([N.actual[(u, t - 12 * j)] for j in range(1, 6)])) < 1e-9


def test_no_look_ahead(folder, monkeypatch):
    """Changing every price after June 1988 leaves all forecasts, spreads and error pools issued up to June 1988 as they were."""
    monkeypatch.setattr(UF, 'cutoffs', lambda b: [pd.Period(f'{y}-{b:02d}', 'M') - 1 for y in range(1980, 1990)])
    monkeypatch.setattr(UT, 'SEASONS', (1984, 1989)); stop, out = pd.Period('1988-06', 'M'), []
    for shock in (False, True):
        d = os.path.join(folder, 'shock' if shock else 'plain'); os.makedirs(d, exist_ok=True)
        P = pd.read_csv(os.path.join(folder, 'us_panel.csv')); P = P[(P.crop == 'wheat') & P.state.isin(['KANSAS', 'MONTANA']) & (P.ym <= '1991-12')].copy()
        if shock:
            late = pd.PeriodIndex(P.ym, freq='M') > stop; P.loc[late, 'y'] *= np.random.default_rng(1).uniform(0.4, 2.5, late.sum())
        P.to_csv(os.path.join(d, 'us_panel.csv'), index=False); pd.read_csv(os.path.join(folder, 'fedfunds.csv')).to_csv(os.path.join(d, 'fedfunds.csv'), index=False)
        UF.main(d, ['wheat']); N = UT.Panel(d, 'wheat'); F = UT.load_forecasts(d, N); Q = UT.advice_quantiles(UT.ensemble(F), N)
        out.append({'forecasts': F[F.o <= stop].drop(columns=['y', 'masked']).reset_index(drop=True), **{w: q[q.o <= stop].drop(columns=['y', 'masked']).reset_index(drop=True) for w, q in Q.items()},
                    'late': F[F.o > stop]['q0.50'].to_numpy()})
    a, b = out
    for k in a:
        if k != 'late':
            assert len(a[k]) and np.array_equal(a[k][UT.QC].to_numpy(), b[k][UT.QC].to_numpy()), k
    assert not np.allclose(a['late'], b['late'])                                                           # the shock does reach later forecasts


def test_intervals_and_readings():
    x = np.random.default_rng(3).normal(0.4, 2.0, 42); d = PT.describe(x, list(range(42)), 1.0, both=True)
    assert d['wide90'][0] <= min(d['ci90'][0], d['boot_t90'][0]) + 1e-12 and d['wide90'][1] >= max(d['ci90'][1], d['boot_t90'][1]) - 1e-12
    for k, side in (('above_minus_margin', d['wide90'][0] > -1), ('above_zero', d['wide90'][0] > 0), ('below_plus_margin', d['wide90'][1] < 1)):
        assert (d['p_both'][k] <= 0.05 + 2e-4) == side                                                     # tests and interval tell the same story
    f = lambda lo, hi: UT.verdict({'wide90': [lo, hi]}, 'A', 'B')
    assert (f(-0.5, 0.5), f(0.2, 0.9), f(0.2, 3), f(-0.5, 3), f(-3, -0.1), f(-3, 0.5), f(-3, 3)) == ('equivalent within 1 point', 'equivalent within 1 point; A slightly better', 'A better', 'A not worse by more than 1 point', 'B better', 'undecided', 'undecided')


def test_harvest_months():
    assert {c: len(d) for c, d in C.HARVEST_END.items()} == {'wheat': 42, 'corn': 41, 'soybeans': 31}
    assert C.HARVEST_END['wheat']['KANSAS'] == 7 and C.HARVEST_END['corn']['OHIO'] == 12 and C.HARVEST_END['soybeans']['IOWA'] == 10
