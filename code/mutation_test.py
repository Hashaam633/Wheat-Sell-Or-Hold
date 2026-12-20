"""
Look-ahead audit (added in v1.18, after an outside review of v1.17). Complements leakage_test.py, which deletes the data after
an origin. Here the data after the origin are kept in place but replaced by random numbers, so code that used a later value, or
the length of the series, would give a different answer. Four parts; the script stops with an error if any check fails.

A. Local models (random walk, seasonal naive, M0, SARIMA, ETS, ECM, Markov-switching AR, M5). For each test case (a series, an
   annual cutoff and an origin, including the policy-change origins of April 2024, October and December 2025, February and July
   2026) every model is run on the true data and on data whose log prices after the origin, and the world price from the origin
   month on (the models use last month's world price, LW1), are replaced by a random walk with large steps. Every forecast at
   every origin up to the test origin must be identical.
B. Global models (LightGBM, quantile regression forest). Their fits are deterministic functions of the training rows and the
   fixed seed, so the check compares the training rows (train_rows) and the inputs at the test origin (features) for every series
   with the same mutation of all series, the world price and the policy rate after the origin.
C. Recalibration (+R) and the ensemble. score_benchmark.recalibrate is run on forecasts whose outcomes after the origin are
   replaced by random numbers; every recalibrated quantile issued up to the origin must be identical. (The ensemble averages
   forecasts issued at the same origin and uses no outcome.)
D. Policy information. The floor and reach that M5 applies (benchmark_local.floor_for) are compared for every origin from October
   2023 to September 2026 and every target 1-12 months ahead with an independent coding from the dated announcements; each
   announcement must have been public by the end of the first origin month that uses it, and the realized 2026 reach (0.16, known
   only in July 2026) must never appear.
E. Decisions. For every primary-panel market-season, rule B (gamma 2) and rule SF (main setting) are rerun with the prices after
   the chosen sale month and the forecasts issued after it replaced by random numbers; the sale month and value must not change.
Output: results/mutation_test.csv (part A), results/lookahead_audit.json (all parts)
"""
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import decisions_v3 as DV
import safety_first as SFm
import score_benchmark as SB
from paths import COMPILED, RESULTS

RNG = np.random.default_rng(20261220)
CASES = [('wfp_wheat_Karachi', 2016, '2016-09'), ('wfp_wheat_Lahore', 2024, '2024-04'), ('wfp_wheat_Multan', 2025, '2025-10'),
         ('wfp_wheat_Multan', 2025, '2025-12'), ('wfp_wheat_Lahore', 2025, '2026-02'), ('wfp_wheat_Peshawar', 2026, '2026-07'),
         ('pbs_whsl_Multan', 2022, '2022-11'), ('fao_flour_Lahore', 2019, '2019-06')]
AUDIT = {}


def mutate_after(s, o, scale=0.5):
    """Same index; every value after period o replaced by a random walk with steps of sd `scale` starting from the value at o."""
    s = s.copy(); after = s.index > o
    if after.any():
        base = s[s.index <= o].iloc[-1]
        s[after] = base + RNG.normal(0, scale, int(after.sum())).cumsum()
    return s


def run_local(s, cut, orgs, uid):
    res = {name: fn(s, cut, orgs) for name, fn in BL.UNI.items()}
    res['m5'] = BL.m_m5(s, cut, orgs, uid, res['sarima'])
    return res


# ---------------------------------------------------------------- A. local models
LW1_TRUE = BL.LW1.copy()
rows = []
for uid, year, org in CASES:
    s = BL.LOGP[uid]; cut = pd.Period(f'{year}-04', 'M'); o = pd.Period(org, 'M')
    orgs = BL.origins_for(uid, cut)
    assert o in orgs, (uid, org)
    upto = [x for x in orgs if x <= o]
    true = run_local(s, cut, upto, uid)
    BL.LW1 = mutate_after(LW1_TRUE, o, scale=0.3)                       # LW1[t] = world price of t - 1: mutated from month o on
    try:
        mut = run_local(mutate_after(s, o), cut, upto, uid)
    finally:
        BL.LW1 = LW1_TRUE
    for name in true:
        d = max(float(np.abs(np.sort(true[name][x], axis=1) - np.sort(mut[name][x], axis=1)).max()) for x in upto)
        rows.append(dict(series=uid, cutoff=str(cut), origin=org, model=name, origins_checked=len(upto), max_abs_diff=d))
A = pd.DataFrame(rows)
A.to_csv(RESULTS + 'mutation_test.csv', index=False, float_format='%.3e')
assert A.max_abs_diff.max() < 1e-10, A.sort_values('max_abs_diff').tail()
AUDIT['A_local'] = {'cases': len(CASES), 'models': int(A.model.nunique()), 'forecasts_compared': int(A.origins_checked.sum()),
                    'max_abs_diff': float(A.max_abs_diff.max())}
print('A. local models:', AUDIT['A_local'])

# ---------------------------------------------------------------- B. global models
LOGP_TRUE = dict(BL.LOGP); MP_TRUE = BL.MP.copy()
B_out = []
for cut_y, org in [(2024, '2024-04'), (2025, '2025-12')]:
    cut = pd.Period(f'{cut_y}-04', 'M'); o = pd.Period(org, 'M')
    X0, y0 = BL.train_rows(cut)
    f0 = {u: BL.features(u, o) for u in BL.SERIES if o in BL.LOGP[u].index}
    BL.LOGP = {u: mutate_after(s, o) for u, s in LOGP_TRUE.items()}
    BL.LW1 = mutate_after(LW1_TRUE, o, scale=0.3)
    mp = MP_TRUE.copy(); mp.loc[mp.index > o, 'policy_rate_pct'] = RNG.uniform(1, 30, int((mp.index > o).sum())); BL.MP = mp
    try:
        X1, y1 = BL.train_rows(cut)
        f1 = {u: BL.features(u, o) for u in f0}
    finally:
        BL.LOGP, BL.LW1, BL.MP = LOGP_TRUE, LW1_TRUE, MP_TRUE
    same_X = X0.shape == X1.shape and np.array_equal(np.nan_to_num(X0, nan=-999), np.nan_to_num(X1, nan=-999)) and np.array_equal(y0, y1)
    same_f = all(np.array_equal(np.nan_to_num(np.array(f0[u], float), nan=-999), np.nan_to_num(np.array(f1[u], float), nan=-999)) for u in f0)
    assert same_X and same_f, (cut, org, same_X, same_f)
    B_out.append({'cutoff': str(cut), 'origin': org, 'training_rows': int(len(y0)), 'series_at_origin': len(f0)})
AUDIT['B_global'] = B_out
print('B. global models:', B_out)

# ---------------------------------------------------------------- C. recalibration
F = SB.add_ensemble(SB.load())
F = F[F.o >= pd.Period('2010-01', 'M')]
C_out = []
for model, uid, org in [('ens', 'wfp_wheat_Lahore', '2024-04'), ('m5', 'wfp_wheat_Multan', '2025-10'), ('sarima', 'wfp_wheat_Quetta', '2025-12'),
                        ('msar', 'wfp_wheat_Peshawar', '2026-02'), ('deepar', 'wfp_wheat_Karachi', '2016-09')]:
    o = pd.Period(org, 'M')
    g = F[(F.model == model) & (F.unique_id == uid)].copy()
    tgt = np.array([oo + int(h) for oo, h in zip(g.o, g.h)])
    gm = g.copy(); later = tgt > o
    gm.loc[later, 'y'] = RNG.normal(0, 1, int(later.sum()))
    r0 = SB.recalibrate(g); r1 = SB.recalibrate(gm)
    r0 = r0[(r0.model == model + '+R') & (r0.o <= o)].sort_values(['o', 'h']); r1 = r1[(r1.model == model + '+R') & (r1.o <= o)].sort_values(['o', 'h'])
    d = float(np.abs(r0[SB.QC].to_numpy() - r1[SB.QC].to_numpy()).max())
    assert len(r0) == len(r1) > 0 and d < 1e-12, (model, uid, org, d)
    C_out.append({'model': model, 'series': uid, 'origin': org, 'outcomes_mutated': int(later.sum()), 'forecasts_compared': len(r0), 'max_abs_diff': d})
AUDIT['C_recalibration'] = C_out
print('C. recalibration:', C_out)

# ---------------------------------------------------------------- D. policy information used by the M5 floor
SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year').support_price_rs40
EVENTS = [  # (date made public, first origin month that may use it, effect) - coded from the sources cited in floor_for and Table 1
    ('2024-04-30', '2024-04', 'Punjab delays procurement and cuts its target (Rs3,900 kept): reach uncertain for the 2024 harvest'),
    ('2024-05-09', '2024-05', 'Punjab says it will not buy: no floor for the 2024 harvest'),
    ('2025-10-20', '2025-10', 'Rs3,500 announced for the 2026 crop, reach unknown: uncertain reach for 2026-season targets'),
    ('2025-12-24', '2025-12', 'federal government: no procurement and no support price (IMF condition): no floor'),
    ('2026-02-22', '2026-02', 'illustrative procurement price of Rs3,500 for the 2026 harvest: uncertain reach for 2026-season targets')]
for date, first, _ in EVENTS:
    assert pd.Timestamp(date).to_period('M') <= pd.Period(first, 'M'), (date, first)   # public by the end of the first origin month


def expected(o, t):
    so, st = BL.season_of(o), BL.season_of(t)
    if o < pd.Period('2024-04', 'M'):
        return (float(SP[so]), 1.0) if so <= 2023 and not pd.isna(SP.get(so)) else (np.nan, 0.0)
    public = [e for e in EVENTS if pd.Period(e[1], 'M') <= o]
    last = public[-1]
    if last[1] == '2024-04':
        return (3900.0, BL.UNCERTAIN_REACH) if st == 2024 else (np.nan, 0.0)
    if last[1] in ('2025-10', '2026-02'):
        return (3500.0, BL.UNCERTAIN_REACH) if st == 2026 else (np.nan, 0.0)
    return (np.nan, 0.0)


n_pairs, reaches = 0, set()
for o in pd.period_range('2023-10', '2026-09', freq='M'):
    for h in range(1, 13):
        t = o + h
        got = BL.floor_for(o, t); exp_ = expected(o, t)
        same = (got[1] == exp_[1]) and ((np.isnan(got[0]) and np.isnan(exp_[0])) or got[0] == exp_[0] or got[1] == 0.0)
        assert same, (str(o), str(t), got, exp_)
        reaches.add(float(got[1])); n_pairs += 1
assert 0.16 not in reaches and reaches <= {0.0, 1.0, BL.UNCERTAIN_REACH}, reaches
AUDIT['D_policy'] = {'origin_target_pairs': n_pairs, 'reaches_used': sorted(reaches), 'events': [e[:2] for e in EVENTS]}
print('D. policy information:', AUDIT['D_policy'])

# ---------------------------------------------------------------- E. decisions
D, price, pol = DV.load()
D = D[D.model.isin(SFm.FORECASTERS) & D.unique_id.isin(DV.PRIMARY)]
cases = DV.build_cases(D, price)
C_ = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv'); cost = dict(zip(C_.season, C_.cost_market_with_rent_rs40kg))
spread, lam = DV.COSTS['base']; n_dec, n_mut = 0, 0
for (m, uid, s), (R, Fq) in cases.items():
    if not 2013 <= s <= 2025:
        continue
    r = pol.get(pd.Period(f'{s}-05', 'M')) + spread; b = cost[s] / price[(uid, pd.Period(f'{s}-05', 'M'))]
    DIST = {'point': {km: np.exp(Fq[km][:, 9:10]) for km in Fq}, 'prob': {km: np.exp(DV.to100(Fq[km])) for km in Fq}}
    for form in ['point', 'prob']:
        for rule in ['B', 'SF']:
            run = (lambda R_, Di: DV.decide(R_, Di, 2, r, lam, form, 'B', 8)) if rule == 'B' else (lambda R_, Di: SFm.decide_sf(R_, Di, r, lam, form, b, 0.10, 'roy'))
            V, k = run(R, DIST); n_dec += 1
            if k < 8:
                R2 = R.copy(); R2[k + 1:] = RNG.uniform(0.3, 3.0, 8 - k)
                D2 = {f: {km: (RNG.uniform(0.3, 3.0, x.shape) if km > k else x) for km, x in DIST[f].items()} for f in DIST}
                V2, k2 = run(R2, D2)
                assert k2 == k and abs(V2 - V) < 1e-12, (m, uid, s, form, rule)
                n_mut += 1
AUDIT['E_decisions'] = {'decisions': n_dec, 'mutated_after_sale': n_mut}
print('E. decisions:', AUDIT['E_decisions'])
json.dump(AUDIT, open(RESULTS + 'lookahead_audit.json', 'w'), indent=1, default=str)
print('LOOK-AHEAD AUDIT PASSED')
