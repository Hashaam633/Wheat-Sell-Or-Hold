"""
Unit tests of the decision and scoring core (added in v1.18). Run from the repository root:  python -m pytest -q tests
The look-ahead audit on the real data is code/mutation_test.py and code/leakage_test.py; the floor mixture is tested in
code/test_mix_floor.py. Tests marked stored_results read files in results/ (python -m pytest -q tests -m stored_results); all others
use made-up inputs only (-m "not stored_results").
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


@pytest.mark.stored_results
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


# ---- v1.21: the exact condition under which point and probabilistic advice differ (Section 6.7), after an outside review
def _one_option(prob_draws, median, g=2, kbar=1):
    """One later sale month (kbar = 1), no storage cost, interest or loss: selling now pays 1, waiting pays the draws."""
    R = np.array([1.0, 1.0])
    DIST = {'point': {0: np.array([[median]])}, 'prob': {0: np.array([prob_draws])}}
    kp = DV.decide(R, DIST, g, 0.0, 0.0, 'point', 'B', kbar)[1]
    kq = DV.decide(R, DIST, g, 0.0, 0.0, 'prob', 'B', kbar)[1]
    return kp, kq


def test_right_skew_makes_the_distribution_wait_while_the_median_sells(monkeypatch):
    # the review's counterexample: 0.98 with probability 0.6 and 1.12 with probability 0.4; at gamma 2 the median (0.98) is
    # below 1 but the certainty equivalent 1 / (0.6 / 0.98 + 0.4 / 1.12) = 1.0316 is above it
    monkeypatch.setattr(DV, 'C_STORE', 0.0)
    draws = np.array([0.98] * 60 + [1.12] * 40)
    ce = DV.u_inv(DV.u(draws, 2).mean(), 2)
    assert abs(ce - 1 / (0.6 / 0.98 + 0.4 / 1.12)) < 1e-12 and ce > 1
    assert _one_option(draws, 0.98) == (0, 1)          # point advice sells now, probabilistic advice waits


def test_left_skew_makes_the_distribution_sell_while_the_median_waits(monkeypatch):
    monkeypatch.setattr(DV, 'C_STORE', 0.0)
    draws = np.array([1.02] * 60 + [0.80] * 40)          # median 1.02 > 1, certainty equivalent 0.919 < 1
    assert _one_option(draws, 1.02) == (1, 0)


def test_both_kinds_of_advice_sell_on_a_tie(monkeypatch):
    monkeypatch.setattr(DV, 'C_STORE', 0.0)
    assert _one_option(np.ones(100), 1.0) == (0, 0)


def test_advice_differs_exactly_when_selling_now_lies_between_the_two_valuations():
    """For random cases, point and probabilistic advice take different actions in the first month exactly when
    min(M, C) <= V < max(M, C), with M and C the best later options valued at the median and at the certainty equivalent
    (the condition the review proves; it needs no symmetry). The best later months may differ between the two."""
    r_ = np.random.default_rng(21)
    n_diff = n_dir = 0
    for _ in range(400):
        g = float(r_.choice([0, 1, 2, 4])); kbar = int(r_.integers(1, 5))
        R = np.exp(r_.normal(0, 0.1, kbar + 1))
        rows = np.exp(r_.normal(r_.normal(0, 0.05), 0.1, (kbar, 100)) + r_.normal(0, 0.08) * r_.exponential(1, (kbar, 100)))
        med = np.median(rows, axis=1, keepdims=True)
        DIST = {'point': {0: med}, 'prob': {0: rows}}
        r, lam = 0.2, 0.003
        V = DV.value(R[0], 0, r, lam)
        UM = max(DV.u(np.array([DV.value(R[0] * med[h, 0], h + 1, r, lam)]), g).mean() for h in range(kbar))
        UC = max(DV.u(DV.value(R[0] * rows[h], h + 1, r, lam), g).mean() for h in range(kbar))
        uv = DV.u(np.array([V]), g).mean()
        DIST1 = {f: {km: DIST[f][0] for km in range(kbar)} for f in DIST}       # only the first month's comparison matters
        p_now = DV.decide(R, DIST1, g, r, lam, 'point', 'B', kbar)[1] == 0
        q_now = DV.decide(R, DIST1, g, r, lam, 'prob', 'B', kbar)[1] == 0
        assert (p_now != q_now) == (min(UM, UC) <= uv < max(UM, UC))
        n_diff += p_now != q_now; n_dir += (p_now and not q_now)
    assert n_diff > 10 and n_dir > 0                   # the random cases include differences in both directions


# ---- v1.22: the paper's worked example, Equation 7, the paired season tests and the two steps of the safety-first rule
def test_the_two_point_example_of_the_paper(monkeypatch):
    # Section 6.5: waiting brings 0.80 with a chance of 60 percent and 2.00 otherwise; selling now is worth 1.00
    monkeypatch.setattr(DV, 'C_STORE', 0.0)
    draws = np.array([0.80] * 60 + [2.00] * 40)
    ce = DV.u_inv(DV.u(draws, 2).mean(), 2)
    assert np.median(draws) == 0.80 and abs(ce - 1 / (0.6 / 0.80 + 0.4 / 2.00)) < 1e-12 and round(ce, 2) == 1.05
    assert _one_option(draws, 0.80) == (0, 1)          # the median says sell, the distribution says wait


@pytest.mark.parametrize('g', [1, 2, 4])
def test_equation_7_is_exact_for_a_lognormal_payoff(g):
    mu, sd = 0.03, 0.12
    z = mu + sd * np.sqrt(2) * np.polynomial.hermite.hermgauss(60)[0]
    w = np.polynomial.hermite.hermgauss(60)[1] / np.sqrt(np.pi)
    v = np.exp(z)
    ce = np.exp(w @ z) if g == 1 else (w @ v ** (1 - g)) ** (1 / (1 - g))
    assert abs((mu - np.log(ce)) - (g - 1) * sd ** 2 / 2) < 1e-10        # median(Z) = mean(Z) = mu


def test_paired_interval_agrees_with_the_test_it_inverts():
    import paired_tests as PT
    x = np.array([0.0, 1.7, 1.4, 0.0, 0.0, -0.3, 0.0, 10.2, 0.2, 7.3, -7.4, -6.5, 22.7])
    lo, hi = PT.ci(x)
    assert abs(lo - DV.signflip_ci(x)[0]) < 1e-9 and abs(hi - DV.signflip_ci(x)[1]) < 1e-9
    assert PT.p_greater(x, lo - 1e-6) <= 0.05 < PT.p_greater(x, lo + 1e-6)
    assert PT.p_greater(-x, -hi - 1e-6) <= 0.05 < PT.p_greater(-x, -hi + 1e-6)
    assert PT.p_greater(np.zeros(13)) == 1.0


def test_safety_first_fallbacks():
    import safety_first as SF
    import safety_first_log as SL
    r_ = np.random.default_rng(5)
    for _ in range(200):                               # with its own fallback the logged rule is the paper's rule
        R = np.exp(r_.normal(0, 0.1, 9)); b = float(r_.uniform(0.85, 1.25))
        dist = {km: np.exp(r_.normal(0.02, 0.15, (8 - km, 100))) for km in range(8)}
        med = {km: np.median(dist[km], axis=1, keepdims=True) for km in dist}
        D = {'prob': dist, 'point': med}
        for form in D:
            assert SL.decide_sf_log(R, D, med, 0.2, 0.003, form, b, 0.10)[:2] == SF.decide_sf(R, D, 0.2, 0.003, form, b, 0.10)
    # no option is safe: a single number gives every option a chance of one and sells at once if that has the highest value;
    # a distribution finds the option with the smaller chance and waits; with a shared fallback both sell
    R = np.ones(9); dist = {km: np.tile(np.r_[np.full(70, 0.90), np.full(30, 1.60)], (8 - km, 1)) for km in range(8)}
    med = {km: np.full((8 - km, 1), 0.90) for km in range(8)}
    D = {'prob': dist, 'point': med}
    run = lambda form, fb: SL.decide_sf_log(R, D, med, 0.0, 0.0, form, 1.2, 0.10, fb)[1]
    assert run('point', 'roy') == 0 and run('prob', 'roy') == 8
    assert run('point', 'median') == 0 and run('prob', 'median') == 0


@pytest.mark.stored_results
def test_the_second_program_agrees_with_the_first():
    """second_chain.py shares no code with the main scripts; its stored result says that every sale is the same."""
    import json
    J = json.load(open(RESULTS + 'second_chain.json'))
    assert J['different'] == 0 and J['sales_compared'] == 1080


def test_crps_of_equally_likely_points():
    import risk_scores as RS
    assert abs(RS.crps_equal_points(np.array([0.3]), 1.0) - 0.7) < 1e-12           # a single number: the absolute error
    assert abs(RS.crps_equal_points(np.array([0.0, 1.0]), 0.0) - 0.25) < 1e-12     # 1/2 - 1/2 x 1/2
    r_ = np.random.default_rng(3)
    for _ in range(20):                                # against the integral of (F(z) - 1{y <= z})^2
        x = np.sort(r_.normal(size=30)); y = float(r_.normal()); z = np.sort(np.r_[x, y]); m = (z[:-1] + z[1:]) / 2
        F = np.searchsorted(x, m, side='right') / len(x)
        assert abs(RS.crps_equal_points(x, y) - float(((F - (y <= m)) ** 2 * np.diff(z)).sum())) < 1e-10


# ---- v1.23: accounting of decisions, influence of harvests, the safety table, Equation 7 at a decision
def _small_panel():
    """Three harvests with 2, 2 and 3 markets; values and sale months chosen by hand so that every pattern occurs."""
    idx = pd.MultiIndex.from_tuples([(2023, 'a'), (2023, 'b'), (2024, 'a'), (2024, 'b'), (2025, 'a'), (2025, 'b'), (2025, 'c')], names=['season', 'unique_id'])
    K = pd.DataFrame({'median': [0, 2, 8, 8, 3, 1, 5], 'recal': [0, 2, 0, 2, 1, 1, 0], 'pr36': [0, 8, 8, 2, 8, 1, 0]}, index=idx)
    path = np.array([1.0, 1.1, 0.9, 1.2, 1.0, 1.3, 1.0, 1.0, 0.8])
    return K.map(lambda k: path[k]), K


def test_three_way_accounting_adds_up():
    import decision_accounting as DA
    V, K = _small_panel(); J, T = DA.three_way(V, K); p = J['patterns']
    assert [p[k]['cases'] for k in ('all the same', 'only the recent errors', 'only the distribution', 'both together', 'all three differ')] == [2, 1, 1, 2, 1]
    for c, a, b in (('r_minus_d', 'pr36', 'recal'), ('d_minus_m', 'recal', 'median'), ('r_minus_m', 'pr36', 'median')):
        whole = 100 * (V[a] - V[b]).groupby(level=0).mean().mean()                   # markets equal within a harvest, then harvests equal
        assert abs(sum(x[c] for x in p.values()) - whole) < 1e-9 and abs(J[c]['mean'] - whole) < 1e-9
    assert p['all the same'] == {'cases': 2, 'r_minus_d': 0.0, 'd_minus_m': 0.0, 'r_minus_m': 0.0} and p['both together']['r_minus_d'] == 0.0
    assert J['r_minus_d']['sales']['changed'] == 3 and J['r_minus_d']['sales']['later'] == 3
    assert np.allclose(T.contribution_r_minus_m, T.contribution_r_minus_d + T.contribution_d_minus_m)


def test_influence_of_one_and_two_harvests():
    import decision_accounting as DA
    idx = pd.MultiIndex.from_product([[1, 2, 3, 4], ['a']], names=['season', 'unique_id'])
    V = pd.DataFrame({'median': [1.0] * 4, 'recal': [1.00, 1.01, 0.98, 1.05], 'pr36': [1.0] * 4}, index=idx); x = DA.influence(V)['d_minus_m']       # 0, 1, -2 and 5 points
    assert abs(x['mean'] - 1.0) < 1e-9 and x['without 1']['sets'] == 4 and x['without 2']['sets'] == 6
    assert x['without 1']['lowest_without'] == [4] and abs(x['without 1']['lowest'] + 1 / 3) < 1e-9 and x['without 1']['same_sign'] == 3
    assert x['without 2']['highest_without'] == [1, 3] and abs(x['without 2']['highest'] - 3.0) < 1e-9


def test_safety_table_weights_harvests_equally():
    import safety_proceeds as SP
    idx = pd.MultiIndex.from_tuples([(1, 'a'), (2, 'a'), (2, 'b')], names=['season', 'unique_id'])
    t = {'V': pd.DataFrame({'median': [0.9, 1.0, 1.0], 'recal': [1.1, 1.0, 1.2], 'pr36': [1.1, 0.8, 1.2]}, index=idx), 'k': pd.DataFrame({'median': [0, 0, 0], 'recal': [1, 0, 2], 'pr36': [1, 3, 2]}, index=idx),
         'b': pd.Series([1.0, 0.9, 0.9], index=idx), 'p': pd.Series([100.0, 200.0, 300.0], index=idx)}
    t['below'] = t['V'].lt(t['b'] - 1e-12, axis=0); o = SP.panel(t, pd.Series(True, index=idx))
    assert [o['ways'][w]['below'] for w in ('median', 'recal', 'pr36')] == [1, 0, 1] and abs(o['ways']['median']['shortfall_all'] - 10 / 3) < 1e-9 and abs(o['ways']['pr36']['shortfall_failed'] - 20.0) < 1e-9
    assert abs(o['d_minus_m']['rupees'] - (20 + 0 + 60) / 3) < 1e-9 and abs(o['d_minus_m']['rupees_equal_seasons'] - (20 + 30) / 2) < 1e-9 and abs(o['d_minus_m']['points_equal_seasons'] - (20 + 10) / 2) < 1e-9
    assert o['r_minus_d']['different_months'] == 1 and o['r_minus_d']['worse'] == 1


def test_equation_7_at_one_decision():
    import switch_errors as SW
    from scipy.stats import norm
    q = 0.02 + 0.10 * norm.ppf(DV.QL)[None, :].repeat(3, 0); R = np.array([1.0] * 9)             # a normal log price change, three waiting times
    now, M, C, A = SW.month(R, np.vstack([q, np.tile(q[:1], (5, 1))])[:8 - 5], 5, 0.2)
    assert len(M) == 3 and (M > C).all() and np.abs(A - (M - C)).max() < 2e-3 and abs(now - np.log(DV.value(1.0, 5, 0.2, 0.003))) < 1e-12


def test_score_of_a_single_number_is_its_absolute_error():
    """Table 2 scores a median treated as certain by putting all 19 quantiles at it: the score is then the absolute error."""
    import matched_scores as MS
    d = pd.DataFrame({c: [0.1, -0.3] for c in DV.QC}); d['y'] = [0.25, 0.05]
    assert np.allclose(MS.quantile_score(d, 'median'), 100 * np.array([0.15, 0.35]))


# ---- v1.24: the waiting threshold, the model sets, the map of headline numbers
def test_a_threshold_can_only_bring_a_sale_forward():
    import threshold_trace as TT
    r_ = np.random.default_rng(11); moved = 0
    for _ in range(200):
        R = np.exp(np.r_[0.0, np.cumsum(r_.normal(0.01, 0.06, 8))]); dist = {km: np.exp(r_.normal(0.02, 0.10, (8 - km, 100))) for km in range(8)}
        p = TT.gains(R, dist, 0.18); k = [TT.sale(p, t) for t in TT.GRID]
        assert k[0] == DV.decide(R, {'prob': dist}, 2, 0.18, TT.LAM, 'prob', 'B', 8)[1]     # without a threshold it is rule B
        assert all(a >= b for a, b in zip(k, k[1:])); moved += k[0] > k[-1]
    assert moved > 20                                  # the cases include sales that a threshold moves


def test_more_model_sets_wait_for_the_registration(tmp_path):
    import model_sets as MS
    p = tmp_path / 'registration.txt'; assert not MS.registered(str(p))
    p.write_text('to be filled in'); assert not MS.registered(str(p))
    p.write_text('https://osf.io/abcde, 2027-01-01 10:00'); assert MS.registered(str(p))
    assert len(MS.ELEVEN) == 11 and len(MS.SEVEN) == 7 and set(MS.SEVEN) | set(sum(MS.FAMILIES.values(), [])) == set(MS.ELEVEN)


def test_a_refitted_forecast_below_zero_becomes_one_percent_of_the_price():
    import deep_refits as DR
    u, o = DV.PRIMARY[0], '2025-04'; q = np.linspace(-150.0, 3450.0, 19); N = pd.DataFrame([[u, o, 9, 'deepar', *q]], columns=['unique_id', 'origin', 'h', 'model'] + DV.QC)
    x = np.exp(DR.as_log_ratios(N, {(u, pd.Period(o, 'M')): 3000.0})[DV.QC].to_numpy(float)[0])
    assert np.allclose(x, np.maximum(q / 3000.0, 0.01)) and (np.diff(x) >= 0).all() and x[0] == pytest.approx(0.01)


def test_a_list_sorted_by_a_score_is_compared_model_by_model():
    import rerun_differences as RD
    ref = {'mcs_all': [{'model': 'msar', 'mcs_pvalue': 0.043}, {'model': 'ens', 'mcs_pvalue': 0.145}], 'cash': [{'model': 'm5', 'p_m5s': 0.043}, {'model': 'm5', 'p_m5s': 0.60}]}
    mac = {'mcs_all': [{'model': 'ens', 'mcs_pvalue': 0.160}, {'model': 'msar', 'mcs_pvalue': 0.040}], 'cash': [{'model': 'm5', 'p_m5s': 0.061}, {'model': 'm5', 'p_m5s': 0.60}]}
    A = dict(RD.leaves(ref)); assert len(RD.sides(A, dict(RD.leaves(mac)))[0]) == 3               # by position two of the three are false alarms
    moved = []; crossed, total = RD.sides(A, dict(RD.leaves(RD.align(ref, mac, moved))))
    assert moved == ['mcs_all'] and total == 4 and crossed == [(('cash', '0', 'p_m5s'), 0.043, 0.061)]


@pytest.mark.stored_results
def test_headline_numbers_round_to_what_is_printed():
    import headline_numbers as HN
    for printed, form, _, _, file, path, _ in HN.ROWS:
        assert form(HN.entry(file, path)) == printed, (printed, file, path)


def test_the_us_additions_average_states_then_crops_then_count_the_sales_that_differ():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'external_us'))
    import us_extra as UX
    i = pd.MultiIndex.from_tuples([('wheat', 'a', 2000), ('wheat', 'b', 2000), ('corn', 'c', 2000), ('wheat', 'a', 2001), ('corn', 'c', 2001)], names=['crop', 'unique_id', 'season'])
    y = UX.yearly(pd.Series([1.0, 3.0, 10.0, 0.0, 4.0], index=i))
    assert y.to_dict() == {2000: 6.0, 2001: 2.0}                  # (mean(1, 3) + 10) / 2, not the mean of the three states
    a, b, ka, kb = [pd.Series(v, index=i) for v in ([1.10, 1.00, 0.90, 1.00, 1.30], [1.00, 1.00, 1.00, 1.00, 1.00], [3, 0, 2, 1, 8], [0, 0, 5, 1, 0])]
    s = UX.split(a, b, ka, kb)
    assert (s['different'], s['first_earlier'], s['first_later'], s['first_better'], s['first_worse']) == (3, 1, 2, 2, 1)
    assert s['mean_gain_when_better'] == pytest.approx(20.0) and s['mean_loss_when_worse'] == pytest.approx(-10.0) and s['mean_absolute'] == pytest.approx(50 / 3)


@pytest.mark.stored_results
def test_the_seven_cases_of_the_us_protocol():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'external_us'))
    import check_us as CU                                         # reads the stored interest rates when it is imported
    examples = [(-0.6, 0.7), (0.2, 0.8), (-0.8, -0.2), (0.3, 1.6), (-0.7, 1.4), (-1.8, -0.2), (-1.4, 1.2)]           # Section 6 of external_us/PROTOCOL.md
    assert [CU.row_of_table(*e) for e in examples] == [1, 2, 3, 4, 5, 6, 7]
    J = __import__('json').load(open(os.path.join(CU.RES, 'us_results.json')))
    assert [CU.row_of_table(*J[c]['primary']['wide90']) for c in ('all crops', 'wheat', 'corn', 'soybeans')] == [1, 6, 5, 1]


def test_recent_errors_were_issued_at_most_35_months_ago_and_their_outcome_is_known(monkeypatch):
    import point_risk as PR
    monkeypatch.setattr(PR, 'WINDOWS', {'pr': None, 'pr36': 36})
    now, h = pd.Period('2020-06', 'M'), 3; col = ['model', 'unique_id', 'o', 'h', 't', 'e']
    base = [('m', u, now - lag, h, now - lag + h, 0.01 * i) for i, (u, lag) in enumerate(itertools.product('abcde', range(5, 12)))]
    D = pd.DataFrame({'unique_id': ['a'], 'o': [now], 'h': [h], **{c: [0.0] for c in DV.QC}})

    def used(way, *lags):                                                   # number of errors behind the advice of June 2020 at a lead of three months
        return PR.pr_quantiles(pd.DataFrame(base + [('m', 'a', now - k, h, now - k + h, 9.9) for k in lags], columns=col), D)[way][1]
    assert used('pr36') == 35 and used('pr36', 35) == 36                   # issued in July 2017: counts
    assert used('pr36', 36) == 35 and used('pr', 36) == 36                 # issued in June 2017: only in the window of all errors
    assert used('pr36', 3) == 36 and used('pr36', 2) == used('pr', 2) == 35   # outcome of June 2020 known, outcome of July 2020 not yet


@pytest.mark.stored_results
def test_both_second_programs_use_the_same_window(monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'external_us'))
    import check_us as CU                                         # both read stored files when they are imported; the errors here are made up
    import second_chain as SC
    now, h = 12 * 2020 + 5, 3; err = [(now - lag, 0.1 * (i % 7) + 0.01 * i) for i, lag in enumerate([2, 3, 4, 7, 12, 20, 28, 34, 35, 36, 37, 48])]
    monkeypatch.setattr(SC, 'errors', {h: [(a, a + h, x) for a, x in err]})
    C = object.__new__(CU.Crop); C.err, C.memo = {h: (np.array([a for a, _ in err]), np.array([x for _, x in err]))}, {}
    for window, lags in ((36, range(3, 36)), (37, range(3, 37)), (None, range(3, 100))):                      # 37: the month at the edge counts as well
        x = np.array([v for a, v in err if now - a in lags]); expected = np.quantile(x, DV.QL) - np.median(x)
        assert np.allclose(SC.spread(now, h, window), expected) and np.allclose(C.spread(now, h, window), expected)


def test_a_value_exactly_at_the_cost_is_not_below_it(monkeypatch):
    import safety_first as SFm
    monkeypatch.setattr(DV, 'C_STORE', 0.0)
    R = np.ones(9); b = 0.9

    def month(levels):                                                      # one later month is as good as the price now or a little better; it is safe if at most 10 of 100 levels are below b
        x = np.full((8, 100), 0.5); x[0] = levels
        return SFm.decide_sf(R, {'d': {k: x[: 8 - k] for k in range(8)}}, 0.0, 0.0, 'd', b, 0.10)[1]
    ten, at = np.r_[np.full(10, 0.8), np.full(90, 1.2)], np.r_[np.full(10, 0.8), b, np.full(89, 1.2)]
    assert month(ten) > 0 and month(at) > 0                                 # ten levels below, and one more exactly at the cost: still safe, so he waits
    assert month(np.r_[np.full(11, 0.8), np.full(89, 1.2)]) == 0            # eleven below: not safe, and selling now is


def test_where_gains_and_losses_cancel():
    import gross_net as GN
    i = pd.MultiIndex.from_tuples([(2013, 'A'), (2013, 'B'), (2014, 'A'), (2014, 'B')], names=['season', 'unique_id']); order = ['unique_id', 'season']
    all_ = pd.Series(True, index=i)
    o = GN.decompose(pd.Series([4.0, -4.0, 2.0, 2.0], index=i), all_, order)                           # the markets of 2013 cancel
    assert (o['gross'], o['net'], o['cancels']['unique_id'], o['cancels']['season']) == (3.0, 1.0, 2.0, 0.0) and (o['gains'], o['losses']) == (2.0, -1.0)
    o = GN.decompose(pd.Series([3.0, 3.0, -3.0, -3.0], index=i), all_, order)                          # the two harvests cancel: the same average, never the same value
    assert (o['gross'], o['net'], o['cancels']['unique_id'], o['cancels']['season']) == (3.0, 0.0, 0.0, 3.0) and o['share_pct'] == {'unique_id': 0.0, 'season': 100.0, 'net': 0.0}
    o = GN.decompose(pd.Series([8.0, 0.0, 0.0, 1e-9], index=i), pd.Series([True, False, False, False], index=i), order)     # rounding in a sale of the same month does not count
    assert (o['changed'], o['better'], o['worse']) == (1, 1, 0) and (o['gross'], o['gross_when_changed'], o['weighted_share_changed_pct']) == (2.0, 8.0, 25.0)


def test_the_order_of_averaging_moves_the_split_but_not_the_gross_or_the_net_difference():
    import gross_net as GN
    r = np.random.default_rng(3); i = pd.MultiIndex.from_tuples([(f'{c}{s}', c, y) for c, n in (('w', 4), ('c', 2), ('s', 3)) for s in range(n) for y in range(2000, 2007)], names=['unique_id', 'crop', 'season'])
    d = pd.Series(r.normal(0.2, 3, len(i)), index=i); ch = pd.Series(r.random(len(i)) < 0.6, index=i); d[~ch] = 0.0
    a, b = [GN.decompose(d, ch, o) for o in (['unique_id', 'crop', 'season'], ['unique_id', 'season', 'crop'])]
    hand = np.mean([np.mean([d.xs((c, y), level=('crop', 'season')).mean() for c in 'wcs']) for y in range(2000, 2007)])           # states of a crop, crops, harvests
    assert a['net'] == pytest.approx(hand) and b['net'] == pytest.approx(hand) and a['gross'] == pytest.approx(b['gross']) and a['gains'] + a['losses'] == pytest.approx(hand)
    assert a['cancels']['unique_id'] == pytest.approx(b['cancels']['unique_id']) and a['cancels']['crop'] != pytest.approx(b['cancels']['crop'])
    for o in (a, b):
        assert sum(o['share_pct'].values()) == pytest.approx(100) and min(o['cancels'].values()) >= 0


def test_a_close_call_is_placed_against_the_month_in_which_the_trainings_part():
    import advice_stability as AS
    assert [AS.label(*x) for x in ((-1, 3), (0, 3), (3, 3), (4, 3))] == ['never', 'before', 'same month', 'after']
    T = pd.DataFrame({'way': 'median', 'season': [2013, 2013, 2014], 'months_five': [2, 1, 3], 'difference_paper': [4.0, 0.0, 6.0]})
    s = AS.shares(T, ['before', 'never', 'same month'])                                                # 2013 has two markets, so its case counts half
    assert s == {'before': 25.0, 'same month': 75.0, 'after': 0.0, 'never': 0.0}


def test_the_moved_risk_keeps_its_shape_and_takes_the_other_median():
    import crossed_forecasts as CF
    q = np.linspace(-0.3, 0.6, 19); row = lambda x: pd.DataFrame([['a', pd.Period('2020-05', 'M'), 1, *x]], columns=['unique_id', 'o', 'h'] + DV.QC)
    out = CF.move(row(q), row(np.linspace(-0.1, 0.1, 19)))[DV.QC].to_numpy(float)[0]
    assert out[9] == pytest.approx(0.0) and np.allclose(np.diff(out), np.diff(q))


def test_yearly_numbers_average_the_states_of_a_crop_and_then_the_three_crops():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'external_us'))
    import us_years as UY
    a = {('wheat', 's1', 2000): (1.10, None), ('wheat', 's2', 2000): (1.30, None), ('corn', 's1', 2000): (1.00, None), ('soybeans', 's1', 2000): (0.90, None)}; b = {k: (1.0, None) for k in a}
    y, crop, n = UY.yearly(a, b, lambda x: 100 * x[0])
    assert y[2000] == pytest.approx((20 + 0 - 10) / 3) and crop[2000, 'wheat'] == pytest.approx(20) and n == {2000: 4}


def test_a_perfect_choice_adds_what_the_better_fixed_way_loses():
    import gross_net as GN
    i = pd.MultiIndex.from_tuples([(2013, 'A'), (2013, 'B'), (2014, 'A'), (2014, 'B')], names=['season', 'unique_id']); d = pd.Series([4.0, -2.0, 0.0, 6.0], index=i)
    o = GN.decompose(d, d != 0, ['unique_id', 'season'])
    assert (o['gross'], o['net'], o['perfect choice']) == (3.0, 2.0, 0.5) and GN.decompose(-d, d != 0, ['unique_id', 'season'])['perfect choice'] == 0.5


def carry_frame():
    """Four cases in two harvests of one crop: later, earlier, the same month twice."""
    import carry as CA
    i = pd.MultiIndex.from_tuples([(2013, 'A'), (2013, 'B'), (2014, 'A'), (2014, 'B')], names=['season', 'unique_id']); K = pd.DataFrame({'a': [3, 0, 2, 0], 'b': [0, 2, 2, 0]}, index=i); r = 0.10
    price = pd.DataFrame({'a': [1.2, 1.0, 1.1, 1.0], 'b': [1.0, 0.9, 1.1, 1.0]}, index=i); V = (price * (1 - 0.003) ** K - 0.003 * K) / (1 + r) ** (K / 12); w = pd.Series(0.25, index=i)
    return CA, V, K, w, r, price, CA.frame(V, K, 'a', 'b', w, pd.Series(r, index=i), pd.Series([100, 100, 112, 112], index=i), 'x')


def test_a_dearer_month_costs_the_way_that_stores_longer():
    CA, V, K, w, r, price, T = carry_frame(); o = CA.exposure(T); f = lambda k: k * 1.1 ** (-k / 12)
    assert o['months'] == [1.25, 1.0] and o['more months'] == 0.25 and o['one point more a month'] == pytest.approx(-0.25 * (f(3) - f(2)))
    dear = (price * (1 - 0.003) ** K - 0.013 * K) / (1 + r) ** (K / 12); move = 100 * (w * ((dear.a - dear.b) - (V.a - V.b))).sum()     # the same sales with a cost of 1.3 instead of 0.3 percent
    assert o['one point more a month'] == pytest.approx(move)


def test_the_price_of_the_farm_adds_the_computed_uncertainty():
    CA, V, K, w, r, price, T = carry_frame(); n = CA.noise(T); g = np.random.default_rng(1); m = 200000; part = lambda x: price[x] * (1 - 0.003) ** K[x] / (1 + r) ** (K[x] / 12)
    both = [(100 * 0.25 * (part('a').iloc[j] * e[0] * (K.a.iloc[j] != K.b.iloc[j]) - part('b').iloc[j] * e[1] * (K.a.iloc[j] != K.b.iloc[j]))) for j in range(4) for e in [g.normal(0, 0.05, (2, m))]]
    assert np.std(sum(both)) == pytest.approx(n['independent'], rel=0.01)                              # sales in the same month (the two cases of 2014) add nothing
    e = {t: g.normal(0, 0.05, m) for t in (100, 102, 103)}; one = 25 * (part('a').iloc[0] * e[103] - part('b').iloc[0] * e[100] + part('a').iloc[1] * e[100] - part('b').iloc[1] * e[102])
    assert np.std(one) == pytest.approx(n['one shock per crop and month'], rel=0.01)
    P = CA.places(T); assert P.loc['A', 'different_pct'] == 50 and P.loc['B', 'harvests'] == 2 and P.loc['A', 'net'] == pytest.approx(50 * (V.a - V.b).iloc[0]) and P.loc['B', 'gross'] == pytest.approx(P.loc['B', 'net'])


def test_the_refitted_trees_see_prices_only(tmp_path, monkeypatch):
    import same_inputs as SI
    seen, full, series = [], SI.BL.features, SI.BL.SERIES; u, o = SI.DV.PRIMARY[0], pd.Period('2020-04', 'M')
    monkeypatch.setattr(SI.BL, 'run_global', lambda: seen.append((list(SI.BL.SERIES), list(SI.BL.features(u, o)))) or [['lgbm', u, '2020-04', 1] + [100.0] * 19]); monkeypatch.setattr(SI, 'OUT', str(tmp_path / 'x.csv.gz'))
    SI.refit()
    assert [len(x[1]) for x in seen] == [5, 5] and seen[0][1] == list(full(u, o))[:5] and seen[0][0] == list(series) and sorted(seen[1][0]) == sorted(SI.DV.PRIMARY)
    assert SI.BL.features is full and SI.BL.SERIES is series and len(full(u, o)) == 8                  # the paper's own inputs are back afterwards


@pytest.mark.stored_results
def test_the_trail_of_evidence_fits_and_a_changed_file_is_found(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'external_us'))
    import check_trail as CT
    pairs = CT.listed('registered_checksums.txt'); assert len(pairs) == 21 and set(CT.compare(pairs).values()) == {'same'}
    (tmp_path / 'code').mkdir(); (tmp_path / 'code' / 'paths.py').write_text('changed'); monkeypatch.setattr(CT, 'ROOT', str(tmp_path))
    out = CT.compare(pairs); assert out['code/paths.py'] == 'DIFFERENT' and list(out.values()).count('not stored') == 20


def small_study(seed=3, n=6, spread=0.08, drift=0.0, cost=True):
    """Made-up cases of one crop: random prices, normal forecasts with the same spread at every level of waiting time."""
    import utility_value as UV
    g = np.random.default_rng(seed); R = np.exp(np.column_stack([np.zeros(n), np.cumsum(g.normal(drift, spread, (n, 8)), axis=1)])); z = UV.norm.ppf(DV.QL)
    h = UV.J0 - UV.K0; q = drift * h[None, :, None] + spread * np.sqrt(h)[None, :, None] * z[None, None, :] + g.normal(0, 0.02, (n, 36, 1)); s2 = np.tile(spread ** 2 * h, (n, 1)).astype(float)
    I = pd.DataFrame({'place': [f'p{i}' for i in range(n)], 'group': 'x', 'season': [2000 + i // 2 for i in range(n)], 'first': 0})
    return UV, UV.Study(I, R, np.full(n, 0.08), {'raw': q, 'recal': q, 'pr36': q, 'pr': q}, s2, {'raw': np.zeros((n, 44, 19))}, np.ones((n, 44)), np.zeros(n, int))


def test_the_discount_is_the_certainty_equivalent_of_a_normal_forecast():
    import utility_value as UV
    x = np.random.default_rng(1).normal(0.05, 0.12, 2_000_000)                                          # log price change, no storage cost or interest
    for g in (2, 4):
        ce = float(DV.u_inv(UV.util(np.exp(x), g).mean(), g)); assert ce == pytest.approx(np.exp(0.05 - (g - 1) * 0.12 ** 2 / 2), rel=2e-3)


def test_a_farmer_who_may_decide_again_never_sells_earlier():
    """Waiting is worth at least as much with the option, so the first month of selling is the same or a later one."""
    for seed in range(5):
        UV, S = small_study(seed, n=40)
        for g in (2, 4):
            k, kb = S.option('recal', g)[0], S.sales('recal', g)[0]; assert (k >= kb).all() and (k == kb).mean() > 0.4


def test_a_certain_forecast_gives_every_risk_aversion_the_same_sale():
    UV, S = small_study(2, n=20); S.q = {w: np.repeat(q[:, :, 9:10], 19, axis=2) for w, q in S.q.items()}
    assert all((S.sales('recal', g)[0] == S.sales('median', 1)[0]).all() for g in UV.GAMMAS) and (S.sales('one number', 1)[0] == S.sales('median', 1)[0]).all()


def test_the_worst_fifth_uses_the_weights():
    import types

    import utility_value as UV
    S = types.SimpleNamespace(w=np.array([0.1, 0.3, 0.3, 0.3])); t = UV.tails(S, np.array([0.5, 0.8, 1.0, 1.2]))
    assert t['worst fifth'] == pytest.approx(100 * ((0.1 * 0.5 + 0.1 * 0.8) / 0.2 - 1)) and t['mean'] == pytest.approx(-5.0) and t['share below a harvest sale'] == pytest.approx(40)


def test_one_test_over_all_risk_aversions_changes_the_signs_of_whole_harvests():
    import utility_value as UV
    d = np.random.default_rng(5).normal(0.4, 1, 10); J = UV.joint(np.column_stack([d, 2 * d, 3 * d]))                 # the same information three times: the p-value of one
    assert J['p, average'] == pytest.approx(DV.signflip_p(d)) and J['p, largest'] == pytest.approx(DV.signflip_p(d))


def test_the_hundred_levels_are_those_of_the_paper():
    import utility_value as UV
    q = np.sort(np.random.default_rng(6).normal(size=(5, 19)), axis=1); assert np.allclose(q @ UV.HUNDRED.T, DV.to100(q))


def test_sure_amounts_undo_the_utility_and_equal_ways_differ_by_nothing():
    UV, S = small_study(4, n=20); v = np.array([0.9, 1.0, 1.3])
    assert all(UV.inverse(UV.util(v, g), g) == pytest.approx(v) for g in (0, 1, 2, 4))
    sold = {(w, g): S.sales(w, g) for w in ('median', 'recal', 'pr36', 'pr', 'one number') for g in UV.GAMMAS} | {('raw', g): S.sales('recal', g) for g in UV.GAMMAS}
    o = UV.sure(S, sold, (1, 2)); assert all(o[str(g)]['R - D'] == {'difference': 0, 'range': {'1': [0, 0], '2': [0, 0]}} for g in UV.GAMMAS)          # the same quantiles in this study
    lo, hi = o['4']['D - M']['range']['1']; assert lo <= o['4']['D - M']['difference'] <= hi and o['1']['S - M']['difference'] == pytest.approx(0)


def test_the_choice_of_the_month_and_its_value_are_kept_apart():
    """The median's advice is the same for every risk aversion, so scoring the advice of one level with the utility of another changes only the distribution's part."""
    UV, S = small_study(7, n=30); sold = {(w, g): S.sales(w, g) for w in ('median', 'recal', 'pr36', 'pr', 'one number') for g in UV.GAMMAS} | {('raw', g): S.sales('recal', g) for g in UV.GAMMAS}
    T = UV.third(S, sold, False)['chosen at (first), valued at (second)']; assert all((sold['median', g][0] == sold['median', 1][0]).all() for g in UV.GAMMAS)
    v, m = sold['recal', 2][1], sold['median', 1][1]; assert T['2, 4']['mean'] == pytest.approx(100 * float((S.w * (UV.util(v, 4) - UV.util(m, 4))).sum()))


def test_no_spread_means_no_discount():
    UV, S = small_study(8, n=20); S.s2 = 0 * S.s2; assert all((S.sales('one number', g)[0] == S.sales('median', g)[0]).all() for g in UV.GAMMAS)


def test_a_plan_that_spreads_the_sale_is_an_average_of_the_months():
    """v1.31: every plan is the weighted mean of what the crop brings month by month, and a way over a plan plus the plan over a harvest sale is the way over a harvest sale."""
    UV, S = small_study(9, n=24); S.fixed = np.arange(24) % 9; sold = {(w, g): S.sales(w, g) for w in ('median', 'recal', 'pr36', 'pr', 'one number') for g in UV.GAMMAS}
    P = UV.spread_sales(S, sold, False); assert len(P['4']) == 13 and all(np.isclose(S.now[:, 0], 1))
    three = P['1']['equal parts in the first 3 months']['over a harvest sale']['money']['mean']; assert three == pytest.approx(100 * float((S.w * ((S.now[:, 0] + S.now[:, 1] + S.now[:, 2]) / 3 - 1)).sum()))
    best = np.array([S.now[i, i % 9] for i in range(24)]); assert P['2']['best past month']['over a harvest sale']['money']['mean'] == pytest.approx(100 * float((S.w * (best - 1)).sum()))
    for name, q in P['4'].items():
        whole = 100 * float((S.w * UV.util(sold['recal', 4][1], 4)).sum()); assert q['recal over it']['utility']['mean'] + q['over a harvest sale']['utility']['mean'] == pytest.approx(whole), name


def test_a_crop_that_is_a_part_of_wealth():
    """v1.31: with the whole wealth in the crop nothing changes; with a share s the farmer has slope one and curvature rho s at a sale at harvest."""
    UV, S = small_study(10, n=30, spread=0.12); sold = {(w, g): S.sales(w, g) for w in ('median', 'recal', 'pr36', 'pr', 'one number') for g in UV.GAMMAS}; J = UV.part_of_wealth(S, sold, False)
    assert J['4']['1']['D - M']['mean'] == pytest.approx(100 * float((S.w * (UV.util(sold['recal', 4][1], 4) - UV.util(sold['median', 4][1], 4))).sum())) and J['6']['0.5']['rho times s'] == 3
    for rho in (2, 4, 6):
        for s in (1, 0.5, 0.25):
            u = lambda v: UV.util(1 - s + s * v, rho) / s; h = 1e-4; assert (u(1 + h) - u(1 - h)) / (2 * h) == pytest.approx(1, abs=1e-5) and (u(1 + h) - 2 * u(1.0) + u(1 - h)) / h ** 2 == pytest.approx(-rho * s, abs=1e-2)


def test_decisions_a_month_earlier_judged_by_utility():
    """v1.32: a way over a harvest sale minus another way over it is the difference between the two; the change is the new number minus the usual one; equal forecasts differ by nothing."""
    UV, S = small_study(11, n=24); h = UV.JL - UV.KL + 1; z = UV.norm.ppf(DV.QL); q = 0.08 * np.sqrt(h)[None, :, None] * z[None, None, :] + np.random.default_rng(5).normal(0, 0.02, (24, 44, 1)); ways = ('median', 'recal', 'pr36', 'raw', 'pr', 'one number')
    S.lag, S.lag_s2 = {w: q for w in ('raw', 'recal', 'pr36', 'pr')}, np.tile(0.08 ** 2 * h, (24, 1)); sold = {(w, g): S.sales(w, g) for w in ways for g in UV.GAMMAS}; J = UV.earlier(S, sold, False)
    for g in UV.GAMMAS:
        a, b = J[str(g)]['over a harvest sale'], J[str(g)]['between the ways']; old = {w: 100 * float((S.w * UV.util(sold[w, g][1], g)).sum()) for w in ways}
        assert b['D - M']['utility']['mean'] == pytest.approx(a['recal']['utility']['mean'] - a['median']['utility']['mean'], abs=1e-9) and b['R - D']['utility']['mean'] == 0 and b['R - D']['change']['mean'] == pytest.approx(old['recal'] - old['pr36'], abs=1e-9)
        assert all(a[w]['change']['mean'] == pytest.approx(a[w]['utility']['mean'] - old[w], abs=1e-9) for w in ways)


def test_with_a_certain_price_the_earlier_decision_is_the_same():
    """v1.32: if every forecast is right and certain, a farmer who decides a month earlier sells in the same month: at once if prices fall, at the end if they rise by more than waiting costs."""
    UV, S = small_study(12, n=6)
    for step, month in ((-0.05, 0), (0.05, 8)):
        R = np.tile(np.exp(step * np.arange(9)), (6, 1)); q, lag = np.tile(step * (UV.J0 - UV.K0)[None, :, None], (6, 1, 19)), np.tile(step * (UV.JL - UV.KL + 1)[None, :, None], (6, 1, 19)); W = ('raw', 'recal', 'pr36', 'pr')
        T = UV.Study(S.index, R, S.r, {w: q for w in W}, np.zeros((6, 36)), {w: lag for w in W}, np.zeros((6, 44)), np.zeros(6, int))
        assert all((T.sales(w, g)[0] == month).all() and (T.lagged(w, g)[0] == month).all() for w in ('median', 'recal', 'one number') for g in (1, 2, 4))


def test_a_risk_aversion_without_any_difference_does_not_count():
    """v1.33: at gamma 1 the discount rule is the median itself; differences that are only rounding (1e-8) have the t value zero and change no p-value."""
    import utility_value as UV
    d = np.random.default_rng(14).normal(0.4, 1, 10); J = UV.joint(np.column_stack([1e-8 * np.arange(10), d, 2 * d])); assert J['t'][0] == 0 and J['p, average'] == pytest.approx(DV.signflip_p(d))


def test_the_share_sold_now_is_the_best_of_all_shares_and_months():
    """v1.33: the farmer who sells in parts finds what a search over every share and every later month finds."""
    import value_split as VS
    r = np.random.default_rng(21); n = 40; A, w, now, later = r.uniform(0, 0.5, n), r.uniform(0.2, 1, n), r.uniform(0.9, 1.1, n), np.exp(r.normal(0.02, 0.15, (n, 3, 50)))
    for g in (1, 2, 4):
        share = VS.choose(A, w, now, later, g, None)
        for i in range(n):
            value = {t: max(float(np.mean(VS.UV.util(A[i] + w[i] * (t / 10 * now[i] + (1 - t / 10) * later[i, j]), g))) for j in range(3)) for t in range(11)}
            assert value[round(10 * share[i])] >= max(value.values()) - 1e-10
        lots = VS.choose(A, np.full(n, 0.75), now, later, g, 4); assert np.allclose(3 * lots, np.rint(3 * lots))                          # three of four lots are left: thirds of what remains


def test_the_parts_of_the_gain_add_up():
    """v1.33: diversification, size and shape add up to the gain; what the farmers store is what they do not sell; the normal distribution of the same size has that size."""
    import value_split as VS
    UV, S = small_study(13, n=30, spread=0.12); T = {(w, g): VS.in_parts(S, w, g) for w in VS.WAYS for g in UV.GAMMAS}; vm = S.sales('median', 2)[1]; J = VS.split(S, vm, {k: t[0] for k, t in T.items()}, False)
    for g in UV.GAMMAS:
        o = {k: J['gamma'][str(g)][k]['sure']['mean'] for k in VS.PARTS}; over = {k: v['sure']['mean'] for k, v in J['gamma'][str(g)]['over a harvest sale'].items()}
        assert o['total'] == pytest.approx(o['diversification'] + o['magnitude'] + o['shape']) == pytest.approx(over['D'] - over['M']) and o['information'] == pytest.approx(o['magnitude'] + o['shape']) == pytest.approx(o['magnitude from past errors'] + o['distribution over past errors'])
        U = S.annual(UV.util(vm, g)); assert VS.contributions(U, g).mean() == pytest.approx(UV.inverse(U.mean(), g)); v, count, first, stored = T['recal', g]; assert (count >= 1).all() and ((first > 1 - 1e-9) == (stored < 1e-9)).all()
    assert np.allclose(VS.z_same(S, 'own size').std(2), VS.z_same(S, 'recal').std(2)) and np.allclose(VS.z_same(S, 'own size').mean(2), S.q['raw'][:, :, 9])


def test_a_certain_forecast_is_sold_in_one_go():
    """v1.33: without risk in the forecast the farmers who may sell in parts do what the median says, in both cases of timing."""
    import value_split as VS
    UV, S = small_study(15, n=24); S.q = {w: np.repeat(q[:, :, 9:10], 19, axis=2) for w, q in S.q.items()}; S.s2 = 0 * S.s2; h = UV.JL - UV.KL + 1
    S.lag, S.lag_s2 = {w: np.tile(np.random.default_rng(16).normal(0, 0.05, (24, 44, 1)), (1, 1, 19)) for w in ('raw', 'recal')}, np.zeros((24, 44)); S.lag['recal'] = S.lag['raw']; assert len(h) == 44
    for w in VS.WAYS:
        for g in (1, 2, 4):
            for before in (False, True):
                v, count, *_ = VS.in_parts(S, w, g, before); assert (count == 1).all() and np.allclose(v, (S.lagged('median', 2) if before else S.sales('median', 2))[1]), (w, g, before)


def test_this_month_and_a_later_month_are_linked_as_in_a_random_walk():
    """v1.33: for a decision a month before the sale the two prices have the spreads of their own forecasts and the correlation 1 over the square root of h."""
    import value_split as VS
    UV, S = small_study(17, n=3); S.lag = {w: np.zeros((3, 44, 19)) for w in ('raw', 'recal')}; h = UV.JL - UV.KL + 1; S.lag_s2 = np.tile(0.01 * h, (3, 1)).astype(float); now, later = VS.z_before(S, 'size', 0, VS.WALK)
    assert np.allclose(now.std(1), 0.1, rtol=0.03) and later.shape == (3, 8, VS.SIDE ** 2)
    for j in range(8):
        assert later[0, j].std() == pytest.approx(0.1 * np.sqrt(j + 2), rel=0.03) and np.corrcoef(now[0], later[0, j])[0, 1] == pytest.approx((j + 2) ** -0.5, abs=0.01)


def test_the_believed_size_of_the_risk():
    """v1.33: a farmer who believes in no risk follows the median with the whole crop; with the right size this is the farmer with the normal distribution; who believes in a very large risk sells most of the crop at harvest."""
    import value_split as VS
    UV, S = small_study(18, n=24, spread=0.1, drift=0.02); med = S.sales('median', 2); half = 0.5 + 0.5 * med[1]
    for g in (2, 4):
        T = {f: VS.in_parts(S, ('own size', f), g) for f in (0, 1, 30)}; N = VS.in_parts(S, 'own size', g)
        assert np.allclose(T[0][0], med[1]) and (T[0][1] == 1).all() and np.array_equal(T[1][0], N[0]) and T[30][2].mean() > 0.6 > T[1][2].mean() > T[0][2].mean()
    J = VS.belief(S, med, N, 4, False, False)
    over = lambda v: 100 * float(UV.inverse(S.annual(UV.util(v, g)).mean(), g) - 1); assert J['0']['over a harvest sale']['mean'] == pytest.approx(over(med[1])) and J['1']['minus the right size']['sure']['mean'] == 0
    for f in (*VS.FACTORS, 'typical size'):
        q = J[str(f)]; assert q['over H']['sure']['mean'] + over(half) == pytest.approx(q['over a harvest sale']['mean']) == pytest.approx(q['minus the right size']['sure']['mean'] + over(N[0]))
    assert J['best factor'] == max(VS.FACTORS, key=lambda f: J[str(f)]['over a harvest sale']['mean']) and J['3']['share sold in the harvest month, percent'] > J['0.5']['share sold in the harvest month, percent'] and J['0']['share sold in the harvest month, percent'] == pytest.approx(100 * float((S.w * (med[0] == 0)).sum()))


def test_the_size_of_the_earlier_harvests_knows_nothing_of_later_ones():
    """v1.33: the size that does not follow the forecasts is the root of the mean variance of the earlier harvests; later forecasts do not change it, and the first harvest has its own mean."""
    import value_split as VS
    UV, S = small_study(19, n=20); y = S.index.season.to_numpy(); S.q['recal'] = S.q['recal'] * np.random.default_rng(20).uniform(0.5, 1.5, (20, 1, 1)); v = VS.spread(S.q['recal']) ** 2; a = VS.typical(S, False)
    for s in range(2000, 2010):
        assert np.allclose(a[y == s] ** 2, v[y < s if s > 2000 else y == s].mean(0))
    S.q['recal'] = np.where((y > 2005)[:, None, None], 3, 1) * S.q['recal']; b = VS.typical(S, False); assert np.array_equal(a[y <= 2006], b[y <= 2006]) and (b[y > 2006] > a[y > 2006]).all()


def test_both_orders_of_the_split_end_at_the_same_farmer():
    """v1.34: over half at harvest or over one sale by the size of the risk, the steps add up to the same gain over the median; a sale in one part is the one sale of the paper."""
    import split_orders as SO
    UV, S = small_study(22, n=30, spread=0.12)
    for g in (1, 2, 4):
        V = SO.farmers(S, g, False); d = {k: SO.VS.compare(S, V[a], V[b], g, False)['sure']['mean'] for k, (a, b) in SO.PAIRS.items()}
        assert d['half at harvest over the median'] + d['then the size and the share'] == pytest.approx(d['the size, one sale, over the median'] + d['then the share']) == pytest.approx(d['the size over the median'])
        assert d['the size, one sale, over half at harvest'] == pytest.approx(d['the size, one sale, over the median'] - d['half at harvest over the median']) and np.allclose(V['D1'], S.sales('recal', g)[1])
        now = S.now; assert all(np.isclose(np.abs(now - V['O'][:, None]).min(1), 0, atol=1e-12))                                               # one sale: the value of a single month
        o = SO.redraw(S, V['N'], V['H'], g); assert o['mean'] == pytest.approx(d['then the size and the share']) and o['ci90'][0] <= o['mean'] <= o['ci90'][1]


def test_a_wrong_size_is_compared_with_the_right_one_directly():
    """v1.34: the difference between two sizes is that of the same farmer with two beliefs; without 2008 one harvest less is used."""
    import split_orders as SO
    UV, S = small_study(23, n=24, spread=0.1, drift=0.02); h = np.sqrt(UV.JL - UV.KL + 1)[None, :, None]; S.lag = {w: np.tile(0.02 * h + 0.1 * h * UV.norm.ppf(DV.QL), (24, 1, 1)) for w in ('raw', 'recal')}
    J, rows = SO.analyse(S, False); o = J['in the month of the sale']; med = S.sales('median', 2); T = SO.VS.in_parts(S, 'own size', 4)
    old = SO.VS.belief(S, med, T, 4, False, False)
    for f in ('0.25', '0.5', '2'):
        assert o['right size minus a wrong size'][f]['4']['sure']['mean'] == pytest.approx(-old[f]['minus the right size']['sure']['mean'])
    assert set(rows.farmer) == {'O', 'N', 'Y'} and len(rows) == 24 * 3 * 5 * 2 and J['cases'] == 24
    q = o['gamma']['4']['then the size and the share']; assert ('without 2008' in q) == bool((S.years == 2008).any())


def test_every_version_is_set_against_the_same_rival():
    """v1.35: leads over the same rival differ by the direct difference; a harvest counts as ahead by its mean utility; the harvest of 2008 is left out or shown alone."""
    import split_orders as SO
    import versions_over_half as VH
    UV, S = small_study(24, n=30, spread=0.12); keep, name = S.years != 2008, 'harvests ahead, behind, equal, by mean utility'; assert (~keep).sum() == 1
    for g in (1, 4):
        V = SO.farmers(S, g, False); a, b, c = (VH.versus(S, V[x], V[y], g, False) for x, y in ('NH', 'DH', 'ND')); assert a['all harvests']['mean'] - b['all harvests']['mean'] == pytest.approx(c['all harvests']['mean'])
        d = S.annual(UV.util(V['N'], g)) - S.annual(UV.util(V['H'], g)); assert a[name] == [int((d > 1e-7).sum()), int((d < -1e-7).sum()), int((np.abs(d) <= 1e-7).sum())] and sum(a[name]) == len(S.years)
        assert VH.versus(S, np.round(V['N'], 8), V['H'], g, False)[name] == a[name] and VH.versus(S, np.round(V['N'], 8), V['N'], g, False)[name] == [0, 0, len(S.years)]      # sales stored with eight digits
        assert VH.versus(S, V['N'], V['N'], g, False)[name] == [0, 0, len(S.years)] and a['2008 alone'] == pytest.approx(float(VH.yearly(S, V['N'], V['H'], g)[~keep][0]))
        u, w = (S.annual(UV.util(V[x], g))[keep].mean() for x in 'NH'); assert a['without 2008']['mean'] == pytest.approx(100 * float(UV.inverse(u, g) - UV.inverse(w, g)))


def test_the_second_us_test_is_read_by_its_protocol():
    """v1.36: the stored yearly numbers give the means of both steps, the case follows from the unrounded ends of the two intervals, Holm's correction never makes a p-value smaller, and step 2 is not read if step 1 fails."""
    import csv
    import json
    top = os.path.join(os.path.dirname(__file__), '..', 'external_us2', 'results'); J = json.load(open(os.path.join(top, 'second_test.json')))['registered']; Y = list(csv.DictReader(open(os.path.join(top, 'second_test_years.csv'), newline='')))
    one, two = (next(v for k, v in J.items() if k.startswith(s)) for s in ('step 1', 'step 2')); assert len(Y) == 42 and [int(r['harvest']) for r in Y] == list(range(1984, 2026))
    for o, k in ((one, 'N - H'), (two, 'D - N')):
        x = np.array([float(r[k]) for r in Y]); assert x.mean() == pytest.approx(o['mean'], abs=1e-8) and (int((x > 0).sum()), int((x < 0).sum())) == (o['positive'], o['negative'])
        assert o['wide90'] == [min(o['ci90'][0], o['boot_t90'][0]), max(o['ci90'][1], o['boot_t90'][1])]
    (l1, u1), (l2, u2) = one['wide90'], two['wide90']; case = 4 if u1 < 0 else 3 if l1 <= 0 else 1 if l2 > -0.25 and u2 < 0.25 else 2; assert J['reading']['case'] == case
    assert case < 3 or 'not read' in J['reading']['shape']; p = J['other tests, p']; h = p['p, corrected (Holm)']; assert len(h) == 6 and all(h[k] >= v and p['holds'][k] == (h[k] <= 0.05) for k, v in p['p'].items())


def test_a_missing_file_of_the_us_test_is_an_error():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'external_us'))
    import check_trail as CT
    parts = [{'external_us/data/fedfunds.csv': 'not stored', 'a': 'same'}, {'external_us/results/us_rows.csv.gz': 'not stored', 'external_us/results/us_forecasts_corn.csv.gz': 'not stored'}]
    assert CT.missing(parts) == ['external_us/data/fedfunds.csv', 'external_us/results/us_rows.csv.gz']
