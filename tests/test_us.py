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


def test_missing_months_at_the_turn_of_the_year(folder, tmp_path):
    """A month without a price removes the one harvest whose nine sale months contain it, also when it lies in the next calendar year,
    and the harvest is listed as left out. A missing harvest month also removes the safety-first reference of the next five years."""
    d = str(tmp_path); P = pd.read_csv(os.path.join(folder, 'us_panel.csv')); pd.read_csv(os.path.join(folder, 'fedfunds.csv')).to_csv(os.path.join(d, 'fedfunds.csv'), index=False)
    gaps = [('corn_ohio', '2001-01', 2000), ('wheat_kansas', '2001-03', 2000), ('soybeans_iowa', '1999-12', 1999), ('wheat_montana', '1995-08', 1995)]
    for u, ym, _ in gaps:
        m = (P.unique_id == u) & (P.ym == ym); assert m.sum() == 1; P.loc[m, 'imputed'] = True
    P.to_csv(os.path.join(d, 'us_panel.csv'), index=False); Ns = {c: UT.Panel(d, c) for c in C.CROPS}
    for u, _, s in gaps:
        N = Ns[u.split('_')[0]]; assert N.ratios(u, s) is None and N.ratios(u, s - 1) is not None and N.ratios(u, s + 1) is not None
    assert [Ns['wheat'].reference('wheat_montana', s) is None for s in range(1995, 2002)] == [False, True, True, True, True, True, False]
    X = pd.DataFrame([(u, s, 'B', 'base', 2) for N in Ns.values() for u in N.states for s in range(1984, 2026) if N.ratios(u, s) is not None], columns=['unique_id', 'season', 'rule', 'variant', 'gamma'])
    out = UT.left_out(X[~((X.unique_id == 'corn_iowa') & (X.season == 2010))], Ns)
    assert {(o['state'], o['season'], o['reason']) for o in out} == {(u, s, 'a sale month without a published price') for u, _, s in gaps} | {('corn_iowa', 2010, 'a forecast is missing')}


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


def test_combined_interval_when_neither_contains_the_other(monkeypatch):
    """The combined interval takes the smaller lower end and the larger upper end. Taking the longer of the two intervals instead would
    say 'not worse' here although one method does not support it."""
    monkeypatch.setattr(PT, 'ci', lambda x, level=0.90, S=None: (-0.9, 1.3)); monkeypatch.setattr(PT, 'boot_t_ci', lambda x, level=0.90, t=None: (-1.1, 0.8))
    d = PT.describe(np.array([0.5, -0.4, 0.3, 0.1]), [1, 2, 3, 4], 1.0, both=True)
    assert d['wide90'] == [-1.1, 1.3] and UT.case(*d['wide90']) == 7 and UT.case(-0.9, 1.3) == 5


def test_every_interval_has_exactly_one_reading():
    """The seven cases of the table in Section 6 of the protocol, written out again as conditions, with ends exactly at -1, 0 and +1."""
    rows = {1: lambda L, U: L > -1 and U < 1 and L <= 0 <= U, 2: lambda L, U: L > 0 and U < 1, 3: lambda L, U: L > -1 and U < 0, 4: lambda L, U: L > 0 and U >= 1,
            5: lambda L, U: -1 < L <= 0 and U >= 1, 6: lambda L, U: L <= -1 and U < 0, 7: lambda L, U: L <= -1 and U >= 0}
    e = 1e-12; ends = [-3, -1 - e, -1, -1 + e, -0.5, -e, 0, e, 0.5, 1 - e, 1, 1 + e, 3]
    for L in ends:
        for U in [u for u in ends if u >= L]:
            assert [c for c, f in rows.items() if f(L, U)] == [UT.case(L, U)], (L, U)
    assert [UT.case(*x) for x in ((-0.6, 0.7), (0.2, 0.8), (-0.8, -0.2), (0.3, 1.6), (-0.7, 1.4), (-1.8, -0.2), (-1.4, 1.2), (-2.2, -1.2))] == [1, 2, 3, 4, 5, 6, 7, 6]     # the protocol's examples
    f = lambda lo, hi: UT.verdict({'wide90': [lo, hi]}, 'A', 'B')
    assert (f(-0.5, 0.5), f(0.2, 0.9), f(0.2, 3), f(-0.5, 3), f(-3, -0.1), f(-3, 0.5), f(-3, 3)) == (
        'case 1: equivalent within 1 point, direction open', 'case 2: equivalent within 1 point, A slightly ahead', 'case 4: A ahead, by more than 1 point: open',
        'case 5: A not worse by more than 1 point, equivalence and direction open', 'case 6: B ahead, by more than 1 point: open', 'case 7: undecided', 'case 7: undecided')
    assert f(1.2, 3) == 'case 4: A ahead, by more than 1 point' and f(-3, -1.2) == 'case 6: B ahead, by more than 1 point'


def test_harvest_months():
    assert {c: len(d) for c, d in C.HARVEST_END.items()} == {'wheat': 42, 'corn': 41, 'soybeans': 31}
    assert C.HARVEST_END['wheat']['KANSAS'] == 7 and C.HARVEST_END['corn']['OHIO'] == 12 and C.HARVEST_END['soybeans']['IOWA'] == 10
