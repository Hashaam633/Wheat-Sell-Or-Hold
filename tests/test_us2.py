"""
Tests of the second U.S. test (external_us2/) on made-up prices: harvest months, the rule for states and crops, the table of readings, the weights, no look-ahead, test T6, the harvest of 2008 on its own, and the second program.
The settings of the two U.S. tests cannot be loaded in one process, so pytest starts this file in a process of its own:  python -m pytest -q tests/test_us2.py   (about six minutes)
"""
import itertools
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def test_in_a_process_of_its_own():
    r = subprocess.run([sys.executable, os.path.abspath(__file__)], capture_output=True, text=True, cwd=ROOT); assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.strip().endswith('8 checks passed'), r.stdout[-500:]


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(ROOT, 'external_us2'))
    import numpy as np
    import pandas as pd
    import settings
    C = settings.install()
    import check2
    import made_up
    import panel2
    import second_test as T

    def quiet(f, *a):
        old, sys.stdout = sys.stdout, open(os.devnull, 'w')
        try:
            return f(*a)
        finally:
            sys.stdout.close(); sys.stdout = old

    def artificial(N, seed=1):
        """A forecast that is not a model: a steady rise, a pull back from the last year's change and a spread that changes from month to month; it uses past prices only."""
        rng = np.random.default_rng(seed); z = np.array([check2.NORMAL.inv_cdf(p) for p in C_LEVELS]); months = pd.period_range('1981-01', '2026-07', freq='M'); wide = np.exp(0.4 * rng.standard_normal((len(N.states), len(months)))); rows = []
        for i, u in enumerate(N.states):
            for j, o in enumerate(months):
                m = -0.5 * np.log(N.actual[u, o] / N.actual[u, o - 12]) if (u, o - 12) in N.actual else 0.0
                for h in range(1, 13):
                    y = np.log(N.actual[u, o + h] / N.actual[u, o]) if (u, o + h) in N.actual else np.nan; q = m * h / 12 + 0.013 * h + 0.05 * h ** 0.5 * wide[i, j] * (z + 0.08 * z ** 2)
                    rows.append(('ens', u, o, h, *np.round(q, 6), y, (u, o) in N.gap or (u, o + h) in N.gap))
        return pd.DataFrame(rows, columns=['model', 'unique_id', 'o', 'h'] + T.UT.QC + ['y', 'masked'])
    C_LEVELS = [round(0.05 * i, 2) for i in range(1, 20)]
    top = tempfile.mkdtemp(prefix='us2_'); folder = os.path.join(top, 'data'); out = os.path.join(top, 'results'); os.makedirs(out); quiet(made_up.main, folder, 3, 4); quiet(panel2.main, folder); done = 0

    # 1. harvest months: number of states, single states, the rule for states with two tables
    H = settings.HARVEST_END; assert {c: len(d) for c, d in H.items()} == {'sorghum': 14, 'barley': 23, 'oats': 32, 'spring_wheat': 10}
    assert (H['sorghum']['KANSAS'], H['sorghum']['TEXAS'], H['barley']['NORTH DAKOTA'], H['barley']['CALIFORNIA'], H['oats']['IOWA'], H['oats']['CALIFORNIA'], H['spring_wheat']['SOUTH DAKOTA']) == (11, 12, 9, 8, 8, 9, 8); done += 1

    # 2. the rule for states and crops
    rule = json.load(open(os.path.join(folder, 'panel_rule.json'))); assert rule['crops that enter'] == C.CROPS and rule['share of months'] == 0.95 and all(len(s) == 3 for s in rule['states that meet the rule'].values())
    def holes(d, plan):                                                             # takes months out of the made-up files: crop, state, first month, number of months
        os.makedirs(d); quiet(made_up.main, d, 3, 3)
        for crop, state, first, n in plan:
            p = os.path.join(d, f'nass_prices_received_{crop}.csv'); X = pd.read_csv(p, dtype=str); ym = X.Year.astype(int) * 12 + X.Period.map({m: i for i, m in enumerate(C.MONTHS)}); X[~((X.State == state) & (ym >= first) & (ym < first + n))].to_csv(p, index=False)
        return d
    a = holes(os.path.join(top, 'a'), [('oats', 'IOWA', 12 * 1990, 5), ('barley', 'IDAHO', 12 * 1991, 6)]); quiet(panel2.main, a); r = json.load(open(os.path.join(a, 'panel_rule.json')))
    assert (r['share of months'], r['longest run of missing months'], len(r['crops that enter'])) == (0.9, 6, 4)                                        # two crops by the first rule, all four by the second
    b = holes(os.path.join(top, 'b'), [('oats', 'IOWA', 12 * 1990, 5)]); quiet(panel2.main, b); r = json.load(open(os.path.join(b, 'panel_rule.json')))
    assert r['share of months'] == 0.95 and 'oats' not in r['crops that enter'] and len(r['crops that enter']) == 3 and set(pd.read_csv(os.path.join(b, 'us_panel.csv')).crop) == set(r['crops that enter'])      # three crops are enough: the rule is not relaxed for the fourth
    c = holes(os.path.join(top, 'c'), [(x, s, 12 * 1990, 40) for x, s in (('oats', 'IOWA'), ('barley', 'IDAHO'), ('sorghum', 'KANSAS'))])
    try:
        quiet(panel2.main, c); raise AssertionError('the program should stop')
    except SystemExit as e:
        assert 'not run' in str(e.code)
    done += 1

    # 3. every pair of intervals has exactly one reading, with ends exactly at 0 and +-0.25
    m, e = 0.25, 1e-12; ends = [-1, -m - e, -m, -m + e, -e, 0, e, m - e, m, m + e, 1]; rows = {1: lambda L, U, l, u: L > 0 and l > -m and u < m, 2: lambda L, U, l, u: L > 0 and (l <= -m or u >= m), 3: lambda L, U, l, u: L <= 0 <= U, 4: lambda L, U, l, u: U < 0}
    pairs = [(x, y) for x in ends for y in ends if x <= y]
    for (L, U), (l, u) in itertools.product(pairs, pairs):
        assert [k for k, f in rows.items() if f(L, U, l, u)] == [T.case((L, U), (l, u))], (L, U, l, u)
    assert [T.case(*x) for x in (((0.1, 0.7), (-0.2, 0.1)), ((0.1, 0.7), (-0.1, 0.3)), ((-0.1, 0.6), (0, 0)), ((-0.7, -0.1), (0, 0)))] == [1, 2, 3, 4]                                                        # the examples of the protocol
    assert [T.direction(x, 'abc') for x in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1), (0, 0.1), (-0.1, 0))] == list('abccc')      # an end that is exactly 0 does not count
    assert T.shape_note((0.1, 0.3)) == 'the shape adds something' and T.shape_note((0.3, 0.5)).endswith('more than the margin') and T.shape_note((-0.1, 0.1)) == 'direction of the shape open'; done += 1

    # 4. test T6: changing the signs of whole years in both sets of numbers leaves the slope as it is; numbers without a link stay what they are
    rng = np.random.default_rng(5); x, old = rng.normal(0.4, 1, 42), rng.normal(0.4, 1, 42); s = rng.choice([-1.0, 1.0], 42); z, b0 = T.beyond_first(x, old); z2, b1 = T.beyond_first(s * x, s * old); assert abs(b0 - b1) < 1e-12 and np.allclose(z2, s * z)
    w = x - old * (x @ old) / (old @ old); assert abs(T.beyond_first(w, old)[1]) < 1e-12; done += 1

    # 5. the study: which state-years enter, and the weights when a crop has no state in a harvest year
    S, left, Qs, errors = quiet(T.study, folder, C.CROPS, artificial); n = S.index.groupby('season').group.nunique(); assert n[2003] == 3 and (n.drop(2003) == 4).all() and not ((S.index.group == 'barley') & (S.index.season == 2003)).any()
    assert ('oats_iowa', 1999) in {(d['state'], d['season']) for d in left} and len(S.r) + len(left) == 12 * 42 and {d['reason'] for d in left} == {'a month without a published price'}
    v = np.random.default_rng(6).normal(size=len(S.r)); plain = S.index.assign(v=v).groupby(['season', 'group']).v.mean().groupby('season').mean(); assert np.allclose(S.annual(v), plain.to_numpy()) and abs(S.w.sum() - 1) < 1e-12
    N = T.UT.Panel(folder, 'oats'); i = np.where((S.index.place == 'oats_minnesota') & (S.index.season == 2010))[0][0]; p = [N.actual['oats_minnesota', pd.Period('2010-09', 'M') + k] for k in range(9)]; assert np.allclose(S.R[i], np.array(p) / p[0]); done += 1

    # 6. no look-ahead: other prices after June 2001 change no sale that was finished by then
    d2 = os.path.join(top, 'shock'); os.makedirs(d2); P = pd.read_csv(os.path.join(folder, 'us_panel.csv')); late = pd.PeriodIndex(P.ym, freq='M') > pd.Period('2001-06', 'M'); P.loc[late, 'y'] *= np.random.default_rng(1).uniform(0.4, 2.5, late.sum())
    P.to_csv(os.path.join(d2, 'us_panel.csv'), index=False); pd.read_csv(os.path.join(folder, 'fedfunds.csv')).to_csv(os.path.join(d2, 'fedfunds.csv'), index=False); S2, *_ = quiet(T.study, d2, C.CROPS, artificial)
    V, V2 = T.farmers(S, sizes=settings.WRONG)[0], T.farmers(S2, sizes=settings.WRONG)[0]; L, L2 = T.farmers(S, before=True)[0], T.farmers(S2, before=True)[0]; early = (S.index.season <= 2000).to_numpy() & (S.index['first'] + 8 <= 12 * 2001 + 5).to_numpy()
    assert early.sum() > 150 and all(np.array_equal(a_[k][early], b_[k][early]) for a_, b_ in ((V, V2), (L, L2)) for k in a_) and not np.allclose(V['D'], V2['D']); done += 1

    # 7. the farmers: the parts add up; a size of zero is the median; with a very large size part of the grain still waits
    d = {k: T.yearly(S, V[a_], V[b_]) for k, (a_, b_) in {'total': 'DM', 'half': 'HM', 'size': 'NH', 'shape': 'DN'}.items()}; assert np.allclose(d['total'], d['half'] + d['size'] + d['shape']); assert np.allclose(V['H'], 0.5 + 0.5 * V['M']) and len(S.years) == 42 and all(np.abs(x).max() > 0.01 for x in d.values())
    c0 = T.VS.contributions(S.annual(T.UV.util(V['D'], 4)), 4); assert abs(c0.mean() - (1 - 3 * float((S.w * T.UV.util(V['D'], 4)).sum())) ** (-1 / 3)) < 1e-12
    Z = T.one_harvest(S, {'now': V, 'before': L}); i = list(S.years).index(2008); assert Z['crops'] == sorted(C.CROPS) and all(abs(Z['now']['all crops'][f'{a_} - {b_}'] - T.yearly(S, V[a_], V[b_])[i]) < 1e-12 for a_, b_ in ('NH', 'OH', 'ZH', 'YH', 'NY'))
    assert Z['now']['sign as expected'] == {k: np.sign(Z['now']['all crops'][k]) == s_ for k, s_ in {'N - H': 1, 'O - H': -1, 'Z - H': -1, 'Y - H': -1}.items()} and abs(Z['now']['all crops']['N - H'] - Z['now']['all crops']['N - Y'] - Z['now']['all crops']['Y - H']) < 1e-9 and Z['size of the risk at harvest, four months ahead']['ratio'] > 0; done += 1

    # 8. the whole program and the second program agree
    keep = []
    for crop in C.CROPS:
        N = T.UT.Panel(folder, crop); keep.append(artificial(N))
    E = pd.concat(keep); true = T.UT.ensemble, T.UT.load_forecasts; T.UT.load_forecasts, T.UT.ensemble = (lambda o, N: E[E.unique_id.isin(N.states)].reset_index(drop=True)), (lambda F: F)
    J = quiet(T.main, folder); T.UT.ensemble, T.UT.load_forecasts = true; assert J['state-seasons'] == len(S.r) and set(J['registered']['other tests, p']['p']) == set(J['registered']['other tests']) and len(J['registered']['other tests']) == 6 and len(J['registered']['fixed in advance, without a test']) == 3
    assert J['described']['split']['in the month of the sale']['4']['magnitude']['mean'] == J['registered'][list(T.STEPS)[0]]['mean'] and quiet(check2.main, folder) == 0, open(os.path.join(out, 'check2.json')).read()[:1500]; done += 1
    print(done, 'checks passed')
