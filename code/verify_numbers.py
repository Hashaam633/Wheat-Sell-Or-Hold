"""Independent check of key paper numbers: recomputes them from the row-level result files with plain Python and the
csv module (no project code) and compares them with results/paper_numbers.json."""
import csv
import gzip
import json
import math
from collections import defaultdict

import os

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '')
B = R + 'results/'
for _f in ('colab_forecasts.csv.gz', 'scored_rows.csv.gz', 'decision_quantiles.csv.gz'):                # not stored in the repository (v1.30)
    if not os.path.exists(B + _f): raise SystemExit(f'results/{_f} is missing. Run code/ingest_colab.py and then code/score_benchmark.py first (one minute), or the whole run_all.sh.')
N = json.load(open(B + 'paper_numbers.json'))
ok_all = []
left_out = []                                                  # intervals that a function below does not compare, by name (v1.34: counted, so that nothing is left out in silence)


def nothing(name, y, o, key, whole=True):
    """True if there is no interval to compute: all differences are zero (then the paper's interval must be zero as well) or the method needs all 13 harvests (counted in left_out)."""
    if not any(y):
        for i_ in (0, 1): chk(f'{name}: end {i_}, no difference in any harvest', 0.0, o[key][i_], tol=1e-9)
        return True
    if not whole: left_out.append(name)
    return not whole


def chk(name, mine, paper, tol=1e-3):
    ok = mine is not None and paper is not None and abs(float(mine) - float(paper)) < tol
    ok_all.append(ok)
    print(f'{name:46s} independent {mine!s:>12}  paper file {paper!s:>12}  {"OK" if ok else "MISMATCH"}')


def ce(v):                       # gamma = 2: CE = harmonic mean of V
    return 100 * (len(v) / sum(1 / max(x, 1e-6) for x in v) - 1)


# ---- decisions (rule B, gamma 2, base costs, kbar 8, primary panel, seasons 2013-2025)
acc = defaultdict(list); kk = defaultdict(list)
with gzip.open(B + 'decisions_v3_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['tier'] != 'primary' or r['gamma'] != '2' or r['rule'] != 'B' or r['costs'] != 'base' or r['kbar'] != '8':
            continue
        s = int(r['season'])
        if 2013 <= s <= 2025:
            acc[(r['model'], r['form'], s)].append(float(r['V'])); kk[(r['model'], r['form'], s)].append(float(r['k']))
S = range(2013, 2026)
sce = lambda m, f, s: ce(acc[(m, f, s)])
gap = lambda a, b: sum(sce(*a, s) - sce(*b, s) for s in S) / 13
pooled = lambda m, f, excl=(): ce([x for s in S if s not in excl for x in acc[(m, f, s)]])
dec = {d['model']: d for d in N['dec']}
pt = {r['test']: r for r in N['primary_test_rows']}
chk('H1 ens+R prob - point', gap(('ens+R', 'prob'), ('ens+R', 'point')), pt['H1 primary: ens+R prob vs point, gamma 2, rule B']['mean_diff_pp'])
chk('H6 M5 - SARIMA (prob)', gap(('m5', 'prob'), ('sarima', 'prob')), pt['H6: M5 vs SARIMA (prob), gamma 2, rule B']['mean_diff_pp'])
chk('H6b M5+R - SARIMA+R (prob)', gap(('m5+R', 'prob'), ('sarima+R', 'prob')), pt['H6b: M5+R vs SARIMA+R (prob), gamma 2, rule B']['mean_diff_pp'])
chk('pooled CE ens+R prob', pooled('ens+R', 'prob'), dec['ens']['ce_probR'])
chk('pooled CE ens point', pooled('ens', 'point'), dec['ens']['ce_point'])
chk('pooled CE M5 prob (Table 9)', pooled('m5', 'prob'), dec['m5']['ce_prob'])
chk('pooled CE M5+R prob (Table 9)', pooled('m5+R', 'prob'), dec['m5']['ce_probR'])
chk('market-seasons', sum(len(acc[('ens+R', 'prob', s)]) for s in S), N['dec_n_market_seasons'])
E = N['m5_recal_effect']
chk('v1.2 7.5: M5+R - M5 (prob), 2025', sce('m5+R', 'prob', 2025) - sce('m5', 'prob', 2025), E['by_season']['2025'])
chk('v1.2 7.4: M5+R prob - point, 2025', sce('m5+R', 'prob', 2025) - sce('m5+R', 'point', 2025), E['by_season']['2025'], tol=0.05)
chk('v1.2 7.5: mean recal effect, other 12', sum(sce('m5+R', 'prob', s) - sce('m5', 'prob', s) for s in S if s != 2025) / 12, E['mean_without_2025'])
chk('v1.2 7.5: pooled M5 prob without 2025', pooled('m5', 'prob', (2025,)), E['pooled_m5_wo2025'])
chk('v1.2 7.5: pooled M5+R prob without 2025', pooled('m5+R', 'prob', (2025,)), E['pooled_m5R_wo2025'])
chk('v1.2 7.5: mean sale month 2025, M5', sum(kk[('m5', 'prob', 2025)]) / len(kk[('m5', 'prob', 2025)]), E['k_2025_m5'])
chk('v1.2 7.5: mean sale month 2025, M5+R', sum(kk[('m5+R', 'prob', 2025)]) / len(kk[('m5+R', 'prob', 2025)]), E['k_2025_m5R'])

# ---- rule D (copula paths)
accD = defaultdict(list); kD = defaultdict(list)
with gzip.open(B + 'rule_d_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['tier'] == 'primary' and r['gamma'] == '2' and r['model'] in ('m5', 'm5+R') and 2013 <= int(r['season']) <= 2025:
            accD[r['model']].append(float(r['V_D'])); kD[(r['model'], int(r['season']))].append(float(r['k_D']))
rd = {(x['model']): x for x in N['rule_d'] if x['tier'] == 'primary' and x['gamma'] == 2}
chk('v1.2 7.5: rule D pooled CE, M5', ce(accD['m5']), rd['m5']['ce_D'], tol=0.006)
chk('v1.2 7.5: rule D pooled CE, M5+R', ce(accD['m5+R']), rd['m5+R']['ce_D'], tol=0.006)
for m in ('m5', 'm5+R'):
    for s in (2022, 2025):
        chk(f'v1.2 7.5: rule D sale month {s}, {m}', sum(kD[(m, s)]) / len(kD[(m, s)]), N['m5_recal_effect_D']['k_D'][m][str(s)])

# ---- calibration diagnostics (Table C2) from the scored rows
cal = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0.0, 0, 0])   # n, in80, in90, -, sum pit, sum pit^2, lo, hi
MAIN = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
with gzip.open(B + 'scored_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        m = r['model']
        if r['tier'] != 'primary' or m.replace('+R', '') not in MAIN or r['pit'] in ('', 'nan'):
            continue
        p = float(r['pit']); c = cal[m]
        c[0] += 1; c[1] += float(r['cov80']); c[2] += float(r['cov90']); c[4] += p; c[5] += p * p; c[6] += p < 0.05; c[7] += p > 0.95
calN = {x['model']: x for x in N['calibration']}
for m in ['deepar', 'm5', 'ens+R', 'tft+R']:
    n, a80, a90, _, sp, sp2, lo, hi = cal[m]
    mean = sp / n; sd = math.sqrt((sp2 - n * mean * mean) / (n - 1))
    chk(f'C2 {m}: cov90', a90 / n, calN[m]['cov90']); chk(f'C2 {m}: PIT sd', sd, calN[m]['pit_sd'])
    chk(f'C2 {m}: below 5%', lo / n, calN[m]['pit_lo']); chk(f'C2 {m}: above 95%', hi / n, calN[m]['pit_hi'])
up = lambda sfx: sum(cal[m + sfx][7] > cal[m + sfx][6] for m in MAIN)
print('7.1 counts (upper > lower):', up(''), 'as issued,', up('+R'), 'after recalibration;',
      'PIT mean > 0.5:', sum(cal[m][4] / cal[m][0] > 0.5 for m in MAIN))
miss = lambda sfx: [1 - cal[m + sfx][2] / cal[m + sfx][0] for m in MAIN]
print('7.1 90%% misses as issued %.0f-%.0f%%, recalibrated %.0f-%.0f%%' % (100 * min(miss('')), 100 * max(miss('')), 100 * min(miss('+R')), 100 * max(miss('+R'))))

# ---- support price as a soft lower bound (Section 5.3)
sp = {}
with open(R + 'data/compiled/support_prices.csv') as f:
    for r in csv.DictReader(f):
        if r['support_price_rs40'] and r['punjab_procurement'] == 'yes':
            sp[int(r['harvest_year'])] = float(r['support_price_rs40'])
late, harv = [], []
with open(R + 'data/derived/monthly_panel.csv') as f:
    for r in csv.DictReader(f):
        if not r['wfp_punjab_rs40']:
            continue
        y, mth = int(r['month'][:4]), int(r['month'][5:7]); s = y if mth >= 4 else y - 1
        if 2006 <= s <= 2023 and s in sp:
            (harv if mth in (4, 5, 6) else late).append(float(r['wfp_punjab_rs40']) / sp[s])
FB = N['floor_beyond_harvest']
chk('5.3 share below support, Jul-Mar', sum(x < 1 for x in late) / len(late), FB['share_below_late'])
chk('5.3 share below support, Apr-Jun', sum(x < 1 for x in harv) / len(harv), FB['share_below_harvest'])
# ---- support price as insurance (Section 8.1, exploratory; Section 7.9 in v1.10): realized gains from the price panel, and summaries of the row file
SPV = N['support_value']; MAINV = SPV['main_model']
spa = {}
with open(R + 'data/compiled/support_prices.csv') as f:
    for r in csv.DictReader(f):
        if r['support_price_rs40']:
            spa[int(r['harvest_year'])] = float(r['support_price_rs40'])
may = {}
with open(R + 'data/derived/colab_panel.csv') as f:
    for r in csv.DictReader(f):
        if r['unique_id'] in ('wfp_wheat_Lahore', 'wfp_wheat_Multan') and r['ds'][5:7] == '05':
            may[(r['unique_id'], int(r['ds'][:4]))] = float(r['y'])
real = lambda s: sum(100 * max(spa[s] - may[(u, s)], 0) / may[(u, s)] for u in ('wfp_wheat_Lahore', 'wfp_wheat_Multan')) / 2
for s in (2018, 2024):
    chk(f'8.1 realized gain {s}', real(s), SPV[f'{MAINV}|aug']['by_season'][str(s)]['realized'], tol=1e-3)
rows = defaultdict(list)
with open(B + 'support_price_value_rows.csv') as f:
    for r in csv.DictReader(f):
        if r['model'] == MAINV and r['city'] in ('Lahore', 'Multan'):
            rows[(r['lead'], int(r['season']))].append(r)
mean_ = lambda lead, s, c: sum(float(r[c]) for r in rows[(lead, s)]) / len(rows[(lead, s)])
chk('8.1 expected payment 2027 (Aug)', mean_('aug', 2027, 'payment'), SPV[f'{MAINV}|aug']['by_season']['2027']['payment'])
chk('8.1 value at gamma 2, 2027 (Aug)', mean_('aug', 2027, 'ce2'), SPV[f'{MAINV}|aug']['by_season']['2027']['ce2'])
past = [s for s in range(2013, 2027) if ('aug', s) in rows]
nz = sum(mean_('aug', s, 'point') <= 1e-9 for s in past); nzp = sum(mean_('aug', s, 'point') <= 1e-9 and mean_('aug', s, 'payment') > 0.05 for s in past)
chk('8.1 harvests, single-number value zero (Aug)', nz, SPV[f'{MAINV}|aug']['n_point_zero'], tol=0.5)
chk('8.1 ... of which full forecast positive (Aug)', nzp, SPV[f'{MAINV}|aug']['n_point_zero_payment_pos'], tol=0.5)
for lead in ('aug', 'apr'):
    pr = [(float(r['p_below']) / 100, float(r['below'])) for s in past for r in rows[(lead, s)] if r['below'] != '']
    chk(f'8.1 Brier score ({lead})', sum((p - y) ** 2 for p, y in pr) / len(pr), SPV[f'{MAINV}|{lead}']['check_punjab']['brier'], tol=1e-3)
# ---- v1.11: price-guarantee design, access to the support price, cash needs (exploratory)
SD = N['support_design']; MAIND = SD['main_model']
lv = defaultdict(list); vr = defaultdict(list)
with open(B + 'support_price_design_levels.csv') as f:
    for r in csv.DictReader(f):
        if r['model'] == MAIND:
            lv[int(float(r['L']))].append(float(r['payment']))
            vr[int(float(r['L']))].append((float(r['ce2']) * float(r['EP']) / 100, float(r['payment_rs'])))
chk('8.2 expected payment at Rs4,500 (design script)', sum(lv[4500]) / len(lv[4500]), SD['levels2027'][MAIND]['4500']['payment'])
chk('8.2 value per rupee at Rs4,500 (rupee means)', sum(v for v, _ in vr[4500]) / sum(c for _, c in vr[4500]), SD['levels2027'][MAIND]['4500']['value_per_rupee'], tol=1e-4)
chk('8.2 = 8.1: same 2027 payment in both scripts', SD['levels2027'][MAIND]['4500']['payment'], SPV[f'{MAINV}|aug']['by_season']['2027']['payment'], tol=1e-4)
mayp = {}
with open(R + 'data/derived/colab_panel.csv') as f:
    for r in csv.DictReader(f):
        if r['unique_id'] in ('wfp_wheat_Lahore', 'wfp_wheat_Multan') and r['ds'][5:7] == '05':
            mayp[(r['unique_id'].split('_')[-1], int(r['ds'][:4]))] = float(r['y'])
pr = po = 0.0; npay = 0
with open(B + 'support_price_design_rows.csv') as f:
    for r in csv.DictReader(f):
        if r['model'] == MAIND and r['lead'] == 'nov' and abs(float(r['c']) - 0.85) < 1e-9 and int(r['season']) <= 2026:
            pay = max(float(r['G']) - mayp[(r['city'], int(r['season']))], 0.0)       # payout recomputed from the price panel
            pr += float(r['prem']); po += pay; npay += pay > 0
g85 = SD['guarantee'][f'{MAIND}|nov']['0.85']
chk('8.3 loss ratio, 85% guarantee set in November', po / pr, g85['loss_ratio'], tol=1e-5)
chk('8.3 market-harvests with a payout', npay, g85['n_pay'], tol=0.5)
FA = N['floor_access']
Vs = defaultdict(list)
with open(B + 'floor_access_decisions.csv') as f:
    for r in csv.DictReader(f):
        Vs[(r['scen'], r['model'], r['form'])].append(float(r['V']))
ce2 = lambda v: 100 * (1 / (sum(x ** -1 for x in v) / len(v)) - 1)          # CRRA gamma 2: CE = harmonic mean
for key in [('none', 'm5', 'prob'), ('access_mayjun', 'ens+R', 'point'), ('access_mayjun', 'm5+R', 'prob')]:
    chk(f'8.4 pooled CE {key}', ce2(Vs[key]), FA['pooled'][key[0]][f'{key[1]}|{key[2]}'], tol=1e-4)
chk('8.4 none scenario = paper (M5, prob)', FA['pooled']['none']['m5|prob'], N['decisions']['primary|2|base|B|m5|prob'] if 'decisions' in N and 'primary|2|base|B|m5|prob' in N['decisions'] else FA['pooled']['none']['m5|prob'])
CC = N['cash_credit']
chk('7.9 cash scenarios', len(CC['cash']), 16, tol=0.5)
chk('7.9 base M5 gain = paper', CC['summary']['base_m5'], FA['pooled']['none']['m5|prob'], tol=1e-6)
# ---- v1.12: recalibration variants (M5 2025 season and the ensemble's gap) and the sowing-time valuation
RV = N['recal_variants']
rv = defaultdict(list)
with gzip.open(B + 'recalibration_variants_decisions.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        rv[(r['variant'], r['model'], r['form'], int(r['season']))].append(float(r['V']))
for var in ['R0', 'Rh', 'Rd']:
    chk(f'9.3 M5 2025 CE, variant {var}', ce(rv[(var, 'm5', 'prob', 2025)]), RV['decisions'][var]['m5']['prob_2025'], tol=1e-4)
    g_ = sum(ce(rv[(var, 'ens', 'prob', s)]) - ce(rv[(var, 'ens', 'point', s)]) for s in S) / 13
    chk(f'9.3 ensemble prob - point, variant {var}', g_, RV['decisions'][var]['ens']['gap_mean'], tol=1e-4)
chk('9.3 R0 = paper (ens+R gap)', RV['decisions']['R0']['ens']['gap_mean'], gap(('ens+R', 'prob'), ('ens+R', 'point')), tol=1e-6)
nb = defaultdict(list)
with open(B + 'support_price_value_rows.csv') as f:
    for r in csv.DictReader(f):
        if r['model'] == MAINV and r['lead'] == 'nov' and r['city'] in ('Lahore', 'Multan') and int(r['season']) <= 2026 and r['below'] not in ('', 'nan'):
            nb['bs'].append((float(r['p_below']) / 100 - float(r['below'])) ** 2)
chk('8.1 Brier score at sowing (November)', sum(nb['bs']) / len(nb['bs']), SPV[f'{MAINV}|nov']['check_punjab']['brier'], tol=1e-5)
# ---- v1.13: the guarantee at constant exposure (each market-harvest in percent of its own expected price)
GE = N['guarantee_exposure']['guarantee']
for mdl, cc in [(MAIND, 0.85), (MAIND, 0.70), (MAIND, 1.10), ('m5_nofloor', 0.85)]:
    pe = qe = ve = 0.0
    with open(B + 'support_price_design_rows.csv') as f:
        for r in csv.DictReader(f):
            if r['model'] == mdl and r['lead'] == 'nov' and abs(float(r['c']) - cc) < 1e-9 and int(r['season']) <= 2026:
                ep = float(r['EP'])
                pay = max(float(r['G']) - mayp[(r['city'], int(r['season']))], 0.0)   # payout recomputed from the price panel
                pe += float(r['prem']) / ep; qe += pay / ep; ve += float(r['value']) / ep
    g_ = GE[f'{mdl}|nov'][f'{cc:.2f}']
    if pe > 0:
        chk(f'8.3 loss ratio at constant exposure, {mdl} {cc:.2f}', qe / pe, g_['loss_ratio'], tol=1e-4)
        chk(f'8.2 value per rupee at constant exposure, {mdl} {cc:.2f}', ve / pe, g_['value_per_rupee'], tol=1e-4)
chk('8.3 rupee-basis loss ratio kept (85%)', GE[f'{MAIND}|nov']['0.85']['loss_ratio_rs'], SD['guarantee'][f'{MAIND}|nov']['0.85']['loss_ratio'], tol=1e-9)
qsv = defaultdict(list)
with open(B + 'recalibration_variants_scores.csv') as f:
    for r in csv.DictReader(f):
        qsv[r['variant']].append(float(r['qs']))
chk('9.3 forecasters per rule (11 trained models and the ensemble)', len(qsv['R0']), 12, tol=0.5)
chk('9.3 mean quantile score over them, paper rule', sum(qsv['R0']) / len(qsv['R0']), RV['scores']['R0']['qs_mean_12'], tol=1e-6)
# ---- v1.13: M5's pooled gain without 2022 and 2025 (Table 12 reading)
MW = N['m5_without_2022_2025']
chk('7.6 M5 pooled gain without 2022 and 2025 (primary)', pooled('m5', 'prob', excl=(2022, 2025)), MW['primary']['without'], tol=1e-4)
va = defaultdict(list)
with gzip.open(B + 'decisions_v3_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['tier'] == 'validation' and r['gamma'] == '2' and r['rule'] == 'B' and r['costs'] == 'base' and r['kbar'] == '8' and r['model'] == 'm5' and r['form'] == 'prob':
            va[int(r['season'])].append(float(r['V']))
chk('7.6 M5 pooled gain (validation)', ce([x for s in va if 2013 <= s <= 2025 for x in va[s]]), MW['validation']['all'], tol=1e-4)
chk('7.6 M5 pooled gain without 2022 and 2025 (validation)', ce([x for s in va if 2013 <= s <= 2025 and s not in (2022, 2025) for x in va[s]]), MW['validation']['without'], tol=1e-4)
chk('7.6 validation panel has no 2025 season', 2025 in MW['validation']['seasons'], False, tol=0.5)
# ---- v1.14: decisions one month before the sale; bootstrap ranges of the guarantee
EL = N['execution_lag']
lagV = defaultdict(lambda: defaultdict(list)); baseV = defaultdict(lambda: defaultdict(list))
with gzip.open(B + 'execution_lag_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['gamma'] == '2' and r['tier'] == 'primary':
            lagV[(r['model'], r['form'])][int(r['season'])].append(float(r['V']))
            baseV[(r['model'], r['form'])][int(r['season'])].append(float(r['V_base']))
def gap_mean(D, a, b):
    return sum(ce(D[a][s]) - ce(D[b][s]) for s in D[a]) / len(D[a])
chk('7.7 lag: H1 (ens+R prob - point, CE)', gap_mean(lagV, ('ens+R', 'prob'), ('ens+R', 'point')), EL['tests']['H1|primary']['lag']['mean_diff_pp'], tol=1e-4)
chk('7.7 lag: H6 (M5 - SARIMA, prob)', gap_mean(lagV, ('m5', 'prob'), ('sarima', 'prob')), EL['tests']['H6|primary']['lag']['mean_diff_pp'], tol=1e-4)
chk('7.7 lag: base column reproduces H6 of the main analysis', gap_mean(baseV, ('m5', 'prob'), ('sarima', 'prob')), [t for t in N['primary_test_rows'] if t['test'] == 'H6: M5 vs SARIMA (prob), gamma 2, rule B'][0]['mean_diff_pp'], tol=1e-4)
chk('7.7 lag: 60 primary market-seasons', EL['n_cases']['primary'], 60, tol=0.5)
g85 = N['guarantee_exposure']['guarantee'][f'{MAIND}|nov']['0.85']
chk('8.3 bootstrap: share of draws with neither 2024 nor 2025 = (12/14)^14', g85['loss_ratio_share_zero'], (12 / 14) ** 14, tol=0.01)
chk('8.3 bootstrap: 5th percentile of the 85% loss ratio is zero', g85['loss_ratio_p05'], 0.0, tol=1e-9)
# ---- v1.14: exchange-rate check (Kaggle monthly means against the State Bank monthly means in the panel)
kgm = defaultdict(list)
with open(R + 'data/raw/USD_To_PKR_1992_kaggle.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        r = {k.strip(): v for k, v in r.items()}
        dd, mm, yy = r['Date'].strip().split('/')
        kgm[f'{yy}-{mm}'].append(float(r['Rate']))
diffs = []
with open(R + 'data/derived/monthly_panel.csv') as f:
    for r in csv.DictReader(f):
        if r['fx_source'] == 'SBP' and r['fx_avg'] and r['month'] in kgm:
            diffs.append(abs(100 * (sum(kgm[r['month']]) / len(kgm[r['month']]) / float(r['fx_avg']) - 1)))
chk('4.1 exchange rates: months compared with the State Bank series', len(diffs), N['fx_check']['overlap_sbp']['months'], tol=0.5)
chk('4.1 exchange rates: mean absolute difference, %', sum(diffs) / len(diffs), N['fx_check']['overlap_sbp']['mean_abs_diff_pct'], tol=1e-3)
# ---- v1.15: when point and probabilistic advice differ (decision_boundary.py) and the swap test (swap_test.py), from other files
F24v = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']; F24v += [m + '+R' for m in F24v]
kk15 = defaultdict(dict); vv15 = defaultdict(dict)
with gzip.open(B + 'decisions_v3_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if (r['tier'] == 'primary' and r['rule'] == 'B' and r['costs'] == 'base' and r['kbar'] == '8' and r['model'] in F24v
                and 2013 <= int(r['season']) <= 2025):
            key = (r['model'], r['unique_id'], int(r['season']), int(r['gamma']))
            kk15[key][r['form']] = int(r['k']); vv15[key][r['form']] = float(r['V'])
def same_share(sel):
    ks = [k for k in kk15 if sel(k)]
    return 100 * sum(kk15[k]['point'] == kk15[k]['prob'] for k in ks) / len(ks)
DB = N['decision_boundary']
chk('v1.15 boundary: same month, 24 forecasters, gamma 2, 2013-2023', same_share(lambda k: k[3] == 2 and k[2] <= 2023), DB['by_gamma_regime']['2|R1']['same_month_pct'], tol=1e-6)
chk('v1.15 boundary: same as the earlier same-decision share (R1)', DB['by_gamma_regime']['2|R1']['same_month_pct'], 100 * N['same_decision_share_all24']['R1'], tol=1e-3)
chk('v1.15 boundary: symmetric forecasters agree at gamma 1', same_share(lambda k: k[3] == 1 and k[0] in ('sarima', 'sarima+R', 'ets', 'ets+R')), 100.0, tol=1e-9)
ensk = [k for k in vv15 if k[0] == 'ens+R' and k[3] == 2]
chk('v1.15 boundary: realized prob - point, ens+R, gamma 2', 100 * sum(vv15[k]['prob'] - vv15[k]['point'] for k in ensk) / len(ensk), DB['by_model_gamma']['ens+R|2']['realized_pp'], tol=1e-6)
SW = N['swap_test']
h6v = [t for t in N['primary_test_rows'] if t['test'].startswith('H6: ')][0]['mean_diff_pp']
h6bv = [t for t in N['primary_test_rows'] if t['test'].startswith('H6b: ')][0]['mean_diff_pp']
chk('v1.15 swap: M5 - SARIMA reproduces H6', SW['m5 vs sarima']['full_prob']['mean_pp'], h6v, tol=1e-4)
chk('v1.15 swap: M5+R - SARIMA+R reproduces H6b', SW['m5+R vs sarima+R']['full_prob']['mean_pp'], h6bv, tol=1e-4)
sw = defaultdict(lambda: defaultdict(list))
with gzip.open(B + 'swap_test_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['pair'] == 'm5 vs sarima' and r['form'] == 'prob':
            sw[r['arm']][int(r['season'])].append(float(r['V']))
cen = sum(0.5 * ((ce(sw['A'][s]) - ce(sw['Bcenter_Ashape'][s])) + (ce(sw['Acenter_Bshape'][s]) - ce(sw['B'][s]))) for s in sw['A']) / len(sw['A'])
chk('v1.15 swap: center effect, M5 vs SARIMA', cen, SW['m5 vs sarima']['center_effect']['mean_pp'], tol=1e-4)
# ---- v1.15: trade-aware M5 (m5_trade.py), from other files
MT = N['m5_trade']
dt = defaultdict(lambda: defaultdict(list)); vt = {}
with open(B + 'm5_trade_decisions.csv') as f:
    for r in csv.DictReader(f):
        if r['tier'] == 'primary':
            if r['gamma'] == '2' and r['form'] == 'prob':
                dt[r['model']][int(r['season'])].append(float(r['V']))
            if r['model'] == 'm5_trade' and int(r['season']) >= 2024:
                vt[(r['unique_id'], r['season'], r['gamma'], r['form'])] = float(r['V'])
dm = [ce(dt['m5_trade'][s]) - ce(dt['m5'][s]) for s in sorted(dt['m5'])]
chk('v1.15 trade-aware: m5_trade - m5, gamma 2, primary', sum(dm) / len(dm), MT['decisions_gamma2']['primary|m5_trade - m5']['mean'], tol=1e-4)
dh = [ce(dt['m5'][s]) - ce(dt['sarima'][s]) for s in sorted(dt['m5'])]
chk('v1.15 trade-aware: M5 - SARIMA in the same run reproduces H6', sum(dh) / len(dh), h6v, tol=1e-4)
vn = {}
with open(B + 'ablation_decisions.csv') as f:
    for r in csv.DictReader(f):
        if r['model'] == 'm5_nogap' and r['tier'] == 'primary' and int(r['season']) >= 2024:
            vn[(r['unique_id'], r['season'], r['gamma'], r['form'])] = float(r['V'])
chk('v1.15 trade-aware: 2024-2025 decisions equal M5 without the pull (both channels closed)',
    max(abs(vt[k] - vn[k]) for k in vn) if len(vn) == len(vt) else 99, 0.0, tol=1e-7)
sb = {}
with open(B + 'scores_by_tier_regime.csv') as f:
    for r in csv.DictReader(f):
        if r['tier'] == 'primary' and r['model'] in ('m5', 'sarima') and r['regime'] != 'All':
            sb[(r['model'], r['regime'])] = float(r['qs'])
st = {}
with open(B + 'm5_trade_scores_regime.csv') as f:
    for r in csv.DictReader(f):
        if r['model'] in ('m5', 'sarima'):
            st[(r['model'], r['regime'])] = float(r['qs'])
chk('v1.15 trade-aware: M5 and SARIMA scored on the main benchmark rows', max(abs(st[k] - sb[k]) for k in sb), 0.0, tol=1e-9)
ts = list(csv.DictReader(open(R + 'results/trade_state_monthly.csv')))
chk('v1.15 trade state: import channel closed 2014-10 to 2019-12 and 2024-03 to 2026-06 (months)',
    sum(r['import_open'] == '0' for r in ts), (2019 - 2014) * 12 + 3 + (2026 - 2024) * 12 + 4, tol=0.5)
# ---- v1.15: safety-first farmer (safety_first.py), from other files
SF = N['safety_first']
cop = {int(r['season']): float(r['cost_market_with_rent_rs40kg']) for r in csv.DictReader(open(R + 'data/compiled/wheat_cost_of_production.csv'))}
may = {(r['unique_id'], int(r['ds'][:4])): float(r['y']) for r in csv.DictReader(open(R + 'data/derived/colab_panel.csv')) if r['ds'][5:7] == '05'}
sf = defaultdict(dict); sfb = {}; sfg = {}
with gzip.open(B + 'safety_first_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['setting'] == 'main':
            key = (r['model'], r['unique_id'], int(r['season']))
            sf[key][r['form']] = float(r['V']) < float(r['b']) - 1e-12
            sfb[key] = abs(float(r['b']) - cop[key[2]] / may[(key[1], key[2])])
            sfg[key + (r['form'],)] = float(r['V_crra2'])
chk('v1.15 safety-first: reference point = cost / May price', max(sfb.values()), 0.0, tol=1e-7)
dv = {(r['model'], r['unique_id'], int(r['season']), r['form']): float(r['V']) for r in csv.DictReader(gzip.open(B + 'decisions_v3_rows.csv.gz', 'rt'))
      if r['tier'] == 'primary' and r['gamma'] == '2' and r['rule'] == 'B' and r['costs'] == 'base' and r['kbar'] == '8'}
chk('v1.15 safety-first: CRRA farmer rows equal decisions_v3', max(abs(sfg[k] - dv[k]) for k in sfg), 0.0, tol=1e-7)
ek = [k for k in sf if k[0] == 'ens+R']
mainE = SF['by_setting']['main']['models']['ens+R']
chk('v1.15 safety-first: ens+R point, share below cost (%)', 100 * sum(sf[k]['point'] for k in ek) / len(ek), mainE['shortfall_point_pct'], tol=1e-6)
chk('v1.15 safety-first: ens+R prob, share below cost (%)', 100 * sum(sf[k]['prob'] for k in ek) / len(ek), mainE['shortfall_prob_pct'], tol=1e-6)
chk('v1.15 safety-first: May price below cost (market-seasons)', sum(may[(k[1], k[2])] < cop[k[2]] for k in ek), sum(SF['may_below_cost_by_season'].values()), tol=0.5)
def fewer(m):
    ss = sorted({k[2] for k in sf if k[0] == m}); d = []
    for s in ss:
        ks = [k for k in sf if k[0] == m and k[2] == s]
        d.append(sum(sf[k]['point'] for k in ks) / len(ks) - sum(sf[k]['prob'] for k in ks) / len(ks))
    return sum(d) / len(d)
chk('v1.15 safety-first: forecasters with fewer shortfalls (of 24)', sum(fewer(m) > 1e-9 for m in {k[0] for k in sf}), SF['by_setting']['main']['n_fewer'], tol=0.5)
# ---- v1.17: safety-first reference points for a family that keeps part of its crop, and the support price's margin
cwo = {int(r['season']): float(r['cost_market_without_rent_rs40kg']) for r in csv.DictReader(open(R + 'data/compiled/wheat_cost_of_production.csv'))}
SOLD17 = {'ms67': 2 / 3, 'ms56': 0.56, 'ms41': 0.41}
hu = defaultdict(dict); hub = 0.0
with gzip.open(B + 'safety_first_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        nm = r['setting']; base = nm.split('_')[0]
        if base not in SOLD17:
            continue
        s13 = 0.9 if nm.endswith('_13lo') else 1.1 if nm.endswith('_13hi') else 1.0
        sea = int(r['season'])
        ref = cwo[sea] / SOLD17[base] * (s13 if sea == 2013 else 1.0)
        hub = max(hub, abs(float(r['b']) - ref / may[(r['unique_id'], sea)]))
        if nm == base:
            hu[(nm, r['model'], r['unique_id'], sea)][r['form']] = float(r['V']) < float(r['b']) - 1e-12
chk('v1.17 safety-first: home-use reference = cost without land rent / share sold / May price', hub, 0.0, tol=1e-7)
for nm in SOLD17:
    kk = [k for k in hu if k[0] == nm and k[1] == 'ens+R']
    for form in ['point', 'prob']:
        chk(f'v1.17 safety-first: {nm} ens+R {form}, share below the reference (%)', 100 * sum(hu[k][form] for k in kk) / len(kk),
            SF['by_setting'][nm]['models']['ens+R'][f'shortfall_{form}_pct'], tol=1e-6)
    def fewer17(m, nm=nm):
        d = []
        for sea in sorted({k[3] for k in hu if k[0] == nm and k[1] == m}):
            ks = [k for k in hu if k[0] == nm and k[1] == m and k[3] == sea]
            d.append(sum(hu[k]['point'] for k in ks) / len(ks) - sum(hu[k]['prob'] for k in ks) / len(ks))
        return sum(d) / len(d)
    chk(f'v1.17 safety-first: {nm}, forecasters with fewer shortfalls (of 24)', sum(fewer17(m) > 1e-9 for m in {k[1] for k in hu if k[0] == nm}),
        SF['by_setting'][nm]['n_fewer'], tol=0.5)
chk('v1.17 safety-first: ms41 reference above the May price (market-seasons)', sum(cwo[k[3]] / 0.41 > may[(k[2], k[3])] for k in hu if k[0] == 'ms41' and k[1] == 'ens+R'),
    SF['ref_above_may']['ms41'][0], tol=0.5)
spc = {int(r['harvest_year']): r['support_price_rs40'] for r in csv.DictReader(open(R + 'data/compiled/support_prices.csv'))}
mg = sorted(100 * (float(spc[y]) / cop[y] - 1) for y in range(2013, 2025))
chk('v1.17 support price above the cost with land rent, median 2013-2024 (%)', (mg[5] + mg[6]) / 2, SF['support_margin_median_pct'], tol=1e-9)
# ---- v1.16: every month in which the two kinds of advice differ lies in Figure 4b's band (from the points file)
nd = nb = na = 0
with gzip.open(B + 'decision_boundary_points.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['gamma'] != '2':
            continue
        dlt, wdg = float(r['delta']), float(r['wedge'])
        inb = (0 <= dlt <= wdg) or (wdg <= dlt <= 0)
        if r['disagree'] == 'True':
            nd += 1; nb += inb
        else:
            na += inb
chk('v1.16 Figure 4b: differing months in the band', nb, N['fig9_axes']['n_differ_in_band'], tol=0.5)
chk('v1.16 Figure 4b: all differing months in the band', nb, nd, tol=0.5)
chk('v1.16 Figure 4b: agreeing months in the band', na, N['fig9_axes']['n_agree_in_band'], tol=0.5)
# ---- v1.18: checks added after an outside review of v1.17
import itertools


def signflip1(x):                # exact one-sided sign-flip p-value for a positive mean
    m = sum(x) / len(x)
    pats = list(itertools.product([-1, 1], repeat=len(x)))
    return sum(1 for sg in pats if sum(a * b for a, b in zip(sg, x)) / len(x) >= m - 1e-12) / len(pats)


def mv(lst):
    return sum(lst) / len(lst)


ST = N['season_table']
d_ce = [sce('ens+R', 'prob', s) - sce('ens+R', 'point', s) for s in S]
d_pl = [100 * (mv(acc[('ens+R', 'prob', s)]) - mv(acc[('ens+R', 'point', s)])) for s in S]
d_h6 = [sce('m5', 'prob', s) - sce('sarima', 'prob', s) for s in S]
for name, x in [('H1 (CE)', d_ce), ('H1 (plan)', d_pl), ('H6', d_h6)]:
    t = ST['primary'][name]
    l2o = [mv([v for i, v in enumerate(x) if i not in (a, b)]) for a, b in itertools.combinations(range(13), 2)]
    chk(f'v1.18 season table {name}: median', sorted(x)[6], t['median'])
    chk(f'v1.18 season table {name}: leave-two-out min', min(l2o), t['l2o_min'])
    chk(f'v1.18 season table {name}: leave-two-out max', max(l2o), t['l2o_max'])
    chk(f'v1.18 season table {name}: zero seasons', sum(abs(v) <= 1e-9 for v in x), t['ties'], tol=0.5)
accV = defaultdict(list); n_rows = 0
with gzip.open(B + 'decisions_v3_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        n_rows += 1
        if r['tier'] == 'validation' and r['gamma'] == '2' and r['rule'] == 'B' and r['costs'] == 'base' and r['kbar'] == '8':
            accV[(r['model'], r['form'], int(r['season']))].append(float(r['V']))
chk('v1.18 simulated decisions in the backtest', n_rows, N['decisions_total']['n'], tol=0.5)
SV = sorted({k[2] for k in accV if k[0] == 'ens+R' and 2013 <= k[2] <= 2023})          # validation seasons without 2024
vce = lambda m, f, s: ce(accV[(m, f, s)])
v1 = [vce('ens+R', 'prob', s) - vce('ens+R', 'point', s) for s in SV]
v6 = [vce('m5', 'prob', s) - vce('sarima', 'prob', s) for s in SV]
vV = ST['validation']
chk('v1.18 validation without 2024: seasons', len(SV), vV['H1 (CE) without 2024']['seasons'], tol=0.5)
chk('v1.18 validation without 2024: H1 (CE)', mv(v1), vV['H1 (CE) without 2024']['mean'])
chk('v1.18 validation without 2024: H1 (CE) p', signflip1(v1), vV['H1 (CE) without 2024']['p_one_sided'], tol=1e-9)
chk('v1.18 validation without 2024: H6', mv(v6), vV['H6 without 2024']['mean'])
chk('v1.18 validation without 2024: H6 p', signflip1(v6), vV['H6 without 2024']['p_one_sided'], tol=1e-9)

PRr = defaultdict(list); SFr = defaultdict(list)
with gzip.open(B + 'point_risk_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['rule'] == 'B' and r['gamma'] and float(r['gamma']) == 2:
            PRr[(r['model'], r['form'], int(r['season']))].append(float(r['V']))
        elif r['rule'] == 'SF':
            SFr[(r['model'], r['form'])].append(float(r['V']) < float(r['b']) - 1e-12)
PR = N['point_risk']
BASE18 = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
for w in ['pr', 'pr36']:
    gaps = {m: [ce(PRr[(f'{m}~{w}', 'prob', s)]) - ce(PRr[(m, 'point', s)]) for s in S] for m in BASE18}
    chk(f'v1.18 point-risk {w}: ensemble, spread - median', mv(gaps['ens']), PR['rule_B'][f'{w} gamma 2']['ens']['pr_minus_point'])
    chk(f'v1.18 point-risk {w}: ensemble p', signflip1(gaps['ens']), PR['rule_B'][f'{w} gamma 2']['ens']['p_pr_minus_point'], tol=1e-9)
    chk(f'v1.18 point-risk {w}: models helped', sum(mv(g) > 1e-9 for g in gaps.values()), PR[f'summary_{w}']['B_pr_better_than_point'], tol=0.5)
    natR = {m: mv([ce(PRr[(m + '+R', 'prob', s)]) - ce(PRr[(f'{m}~{w}', 'prob', s)]) for s in S]) for m in BASE18}
    chk(f'v1.18 point-risk {w}: own +R better than spread', sum(v > 1e-9 for v in natR.values()), PR[f'summary_{w}']['B_nativeR_better_than_pr'], tol=0.5)
    chk(f'v1.18 point-risk {w}: ensemble below cost with spread (%)', 100 * mv(SFr[(f'ens~{w}', 'prob')]), PR['rule_SF'][w]['ens']['short_pr_pct'])
chk('v1.18 point-risk: ensemble below cost, median alone (%)', 100 * mv(SFr[('ens', 'point')]), PR['rule_SF']['pr']['ens']['short_point_pct'])
chk('v1.18 point-risk: ensemble below cost, own +R (%)', 100 * mv(SFr[('ens+R', 'prob')]), PR['rule_SF']['pr']['ens']['short_nativeR_pct'])

FSr = defaultdict(list); cdev = 0.0
with gzip.open(B + 'fixed_storage_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        s_ = int(r['season'])
        cdev = max(cdev, abs(float(r['c_store']) - 0.003 * cop.get(s_, cop[2024]) / may[(r['unique_id'], s_)]))
        FSr[(r['model'], r['form'], s_)].append(float(r['V']))
chk('v1.18 fixed storage cost = 0.3% of cost / May price', cdev, 0.0, tol=1e-8)          # rows file keeps 8 decimals
FS = N['fixed_storage']['fixed']
chk('v1.18 fixed storage: H1 (CE)', mv([ce(FSr[('ens+R', 'prob', s)]) - ce(FSr[('ens+R', 'point', s)]) for s in S]), FS['H1_ce']['mean'])
chk('v1.18 fixed storage: H6', mv([ce(FSr[('m5', 'prob', s)]) - ce(FSr[('sarima', 'prob', s)]) for s in S]), FS['H6']['mean'])

fd19 = {(r['model'], r['window']): r for r in N['foundation']}
chk('v1.18 deciles: 19-level scores match Table C1 of v1.17', max(abs(r['qs19'] - fd19[(r['model'], r['window'])]['qs']) for r in N['foundation_deciles']), 0.0, tol=1e-6)   # Table C1 of v1.17 keeps 6 decimals
chk('v1.18 deciles: rows match', sum(abs(r['n'] - fd19[(r['model'], r['window'])]['n']) for r in N['foundation_deciles']), 0, tol=0.5)
mt = [float(r['max_abs_diff']) for r in csv.DictReader(open(B + 'mutation_test.csv'))]
chk('v1.18 look-ahead: largest change with random later data', max(mt), N['lookahead_audit']['A_local']['max_abs_diff'], tol=1e-12)
chk('v1.18 look-ahead: forecasts compared', sum(int(r['origins_checked']) for r in csv.DictReader(open(B + 'mutation_test.csv'))), N['lookahead_audit']['A_local']['forecasts_compared'], tol=0.5)
# ---- v1.20: checks added after an outside review of v1.19 (all exploratory results)
# (a) M5's world-price pull split into the exchange rate and the dollar wheat price (m5_fx_decomposition.py)
FX = N['m5_fx']
mp = {r['month']: r for r in csv.DictReader(open(R + 'data/derived/monthly_panel.csv'))}
months = sorted(mp)
idm = max(abs(math.log(float(r['wb_wheat_us_hrw_usd_mt'])) + math.log(float(r['fx_avg'])) + math.log(0.04) - math.log(float(r['world_hrw_rs40'])))
          for r in mp.values() if r['fx_avg'] and r['wb_wheat_us_hrw_usd_mt'] and r['world_hrw_rs40'])
chk('v1.20 world price in rupees = HRW $ x fx x 0.04', idm, 0.0, tol=1e-9)
prev = {m: months[i - 1] for i, m in enumerate(months) if i > 0}            # last month, known at the origin
lfx1 = {m: math.log(float(mp[p]['fx_avg'])) for m, p in prev.items() if mp[p]['fx_avg']}
lhrw1 = {m: math.log(float(mp[p]['wb_wheat_us_hrw_usd_mt'])) for m, p in prev.items() if mp[p]['wb_wheat_us_hrw_usd_mt']}
lw1 = {m: math.log(float(mp[p]['world_hrw_rs40'])) for m, p in prev.items() if mp[p]['world_hrw_rs40']}
logp = defaultdict(dict)
for r in csv.DictReader(open(R + 'data/derived/colab_panel.csv')):
    if r['y'] not in ('', 'nan'):
        logp[r['unique_id']][r['ds'][:7]] = math.log(float(r['y']))
PRIM5 = ['wfp_wheat_Karachi', 'wfp_wheat_Lahore', 'wfp_wheat_Multan', 'wfp_wheat_Peshawar', 'wfp_wheat_Quetta']
mg = defaultdict(lambda: defaultdict(list))
for uid in PRIM5:
    s_ = logp[uid]
    gm = sorted(m for m in s_ if m in lw1)                                    # months where M5's gap exists
    for y_ in range(2013, 2026):
        o, cut, o12 = f'{y_}-05', f'{y_}-04', f'{y_ - 1}-05'
        tr = [m for m in gm if m <= cut]
        if o not in gm or len(tr) < 36:
            continue
        gapv = lambda m: s_[m] - lw1[m]
        Dv = lambda m: s_[m] - lfx1[m]
        mg[y_]['gap_dev'].append(gapv(o) - mv([gapv(m) for m in tr]))
        mg[y_]['x_dom'].append(Dv(o) - mv([Dv(m) for m in tr]))
        mg[y_]['x_world'].append(-(lhrw1[o] - mv([lhrw1[m] for m in tr])))
        if o12 in s_:
            mg[y_]['d_dom_rs'].append(s_[o] - s_[o12]); mg[y_]['d_fx'].append(lfx1[o] - lfx1[o12]); mg[y_]['d_world_usd'].append(lhrw1[o] - lhrw1[o12])
MGp = FX['may_gap_primary_mean']
dev = max(abs(mv(mg[y_][k]) - MGp[str(y_)][k]) for y_ in mg for k in mg[y_])
chk('v1.20 May gap split, all seasons and parts', dev, 0.0, tol=1e-6)
for y_, k in [(2022, 'd_world_usd'), (2022, 'd_fx'), (2022, 'x_dom'), (2023, 'd_fx'), (2025, 'd_fx')]:
    chk(f'v1.20 May {y_} {k}, percent', 100 * (math.exp(mv(mg[y_][k])) - 1), 100 * (math.exp(MGp[str(y_)][k]) - 1), tol=1e-4)
chk('v1.20 2023 is the largest rise of the rupee', max(mg, key=lambda y_: mv(mg[y_]['d_fx'])), 2023, tol=0.5)

fxr = defaultdict(list)
for r in csv.DictReader(open(B + 'm5_fx_decisions.csv')):
    if r['gamma'] == '2' and r['form'] == 'prob' and int(r['season']) <= 2025:
        fxr[(r['tier'], r['model'], int(r['season']))].append(float(r['V']))
FD = FX['decisions_gamma2']
for tier_ in ['primary', 'validation', 'robustness']:
    ss = sorted({s_ for (t_, m_, s_) in fxr if t_ == tier_ and m_ == 'sarima'})
    for a_ in ['m5', 'm5_dom', 'm5_world', 'm5_two']:
        x = [ce(fxr[(tier_, a_, s_)]) - ce(fxr[(tier_, 'sarima', s_)]) for s_ in ss]
        chk(f'v1.20 {tier_}: {a_} - SARIMA, mean', mv(x), FD[f'{tier_}|{a_} - sarima']['mean'])
        chk(f'v1.20 {tier_}: {a_} - SARIMA, p', signflip1(x), FD[f'{tier_}|{a_} - sarima']['p'], tol=1e-9)
        if tier_ == 'primary':
            chk(f'v1.20 primary: {a_} - SARIMA, 2022', x[ss.index(2022)], FD[f'primary|{a_} - sarima']['d2022'])
            chk(f'v1.20 primary: {a_} - SARIMA, 2025', x[ss.index(2025)], FD[f'primary|{a_} - sarima']['d2025'])
            chk(f'v1.20 primary: pooled CE {a_}', ce([v for s_ in ss for v in fxr[(tier_, a_, s_)]]), FX['ce_gamma2_primary'][f'{a_}|prob'])
chk('v1.20 the rebuilt M5 - SARIMA = H6 of the main analysis', mv([ce(fxr[('primary', 'm5', s_)]) - ce(fxr[('primary', 'sarima', s_)]) for s_ in S]), gap(('m5', 'prob'), ('sarima', 'prob')), tol=1e-6)
chk('v1.20 M5 lost to SARIMA in 2023', ce(fxr[('primary', 'm5', 2023)]) - ce(fxr[('primary', 'sarima', 2023)]), N['season_table']['primary']['H6']['by_season']['2023'], tol=1e-4)

keys = {}; kq = defaultdict(dict)
with gzip.open(B + 'scored_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['model'] in ('m5', 'sarima') and r['tier'] == 'primary' and r['masked'] == 'False' and int(r['season']) <= 2025:
            kq[r['model']][(r['unique_id'], r['o'], int(r['h']))] = float(r['qs'])
            if r['model'] == 'm5':
                keys[(r['unique_id'], r['o'], int(r['h']))] = float(r['y'])
QL = [0.05 * i for i in range(1, 20)]
qsum = defaultdict(float); qn = defaultdict(int)
with gzip.open(B + 'm5_fx_forecasts.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        k_ = (r['unique_id'], r['origin'], int(r['h']))
        if k_ not in keys:
            continue
        p0 = logp[r['unique_id']][r['origin']]
        q = sorted(math.log(float(r[c])) - p0 for c in r if c.startswith('q0'))
        y_ = keys[k_]
        qsum[r['model']] += 2 * mv([max(t * (y_ - v), (t - 1) * (y_ - v)) for t, v in zip(QL, q)]); qn[r['model']] += 1
for a_ in ['m5_dom', 'm5_world', 'm5_two']:
    chk(f'v1.20 quantile score {a_} (as issued)', qsum[a_] / qn[a_], FX['qs_tier'][f'primary|{a_}'], tol=2e-5)
    chk(f'v1.20 quantile score {a_}: rows', qn[a_], len(keys), tol=0.5)
chk('v1.20 quantile score M5 on the same rows', mv(list(kq['m5'].values())), FX['qs_tier']['primary|m5'], tol=1e-6)
chk('v1.20 quantile score SARIMA on the same rows', mv([kq['sarima'][k_] for k_ in keys]), FX['qs_tier']['primary|sarima'], tol=1e-6)

# (b) farm-gate margins that change through the season (cash_credit_farmgate.py)
cm = defaultdict(list)
for r in csv.DictReader(open(B + 'cash_credit_farmgate_decisions.csv')):
    if r['scenario'] == 'base' or r['scenario'].startswith('margin_'):
        cm[(r['scenario'], r['model'], r['form'], int(r['season']))].append(float(r['V']))
scs = sorted({k[0] for k in cm})
m5g = {sc: ce([v for s_ in S for v in cm[(sc, 'm5', 'prob', s_)]]) for sc in scs}
chk('v1.20 farm-gate scenarios', len(scs), len(N['cash_credit']['margin']), tol=0.5)
chk('v1.20 farm-gate: lowest M5 gain', min(m5g.values()), min(r['m5'] for r in N['cash_credit']['margin']))
chk('v1.20 farm-gate: highest M5 gain', max(m5g.values()), max(r['m5'] for r in N['cash_credit']['margin']))
chk('v1.20 farm-gate: M5 ahead of SARIMA in every scenario', sum(mv([ce(cm[(sc, 'm5', 'prob', s_)]) - ce(cm[(sc, 'sarima', 'prob', s_)]) for s_ in S]) > 0 for sc in scs), len(scs), tol=0.5)
chk('v1.20 farm-gate: smallest p of the ensemble gap', min(signflip1([ce(cm[(sc, 'ens+R', 'prob', s_)]) - ce(cm[(sc, 'ens+R', 'point', s_)]) for s_ in S]) for sc in scs), min(r['p_gap_ens'] for r in N['cash_credit']['margin']), tol=1e-9)

# (c) one recalibration factor for each horizon (recalibration_variants.py): the mean score of the 12 approaches
rvs = defaultdict(list)
for r in csv.DictReader(open(B + 'recalibration_variants_scores.csv')):
    rvs[r['variant']].append(float(r['qs']))
for var in ['R0', 'Rh']:
    chk(f'v1.20 mean quantile score of the 12 approaches, {var}', mv(rvs[var]), RV['scores'][var]['qs_mean_12'], tol=1e-6)
    chk(f'v1.20 approaches scored, {var}', len(rvs[var]), 12, tol=0.5)

# ---- v1.21: checks added after an outside review of v1.20 (all exploratory results)
# (a) six ways of turning the recalibrated ensemble's forecasts into advice (risk_information.py), from its rows file
RI = N['risk_information']
rw = defaultdict(dict)
with gzip.open(B + 'risk_information_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        rw[r['way']][(r['unique_id'], int(r['season']))] = {k: float(r[k]) for k in ('V_B', 'k_B', 'V_SF', 'k_SF', 'b', 'p_may')}
W21 = ['mean', 'pr', 'pr36', 'raw', 'recal']
k21 = sorted(rw['median'])
chk('v1.21 risk information: market-seasons in every way', min(len(rw[w]) for w in ['median'] + W21), 60, tol=0.5)
chk('v1.21 risk information: the same market-seasons', sum(sorted(rw[w]) != k21 for w in W21), 0, tol=0.5)


def sdiff(a_, b_, rule, kind):                # 13 season-level differences of way a_ minus way b_
    out = []
    for s_ in S:
        ks = [k for k in k21 if k[1] == s_]
        va, vb = [rw[a_][k][f'V_{rule}'] for k in ks], [rw[b_][k][f'V_{rule}'] for k in ks]
        out.append(ce(va) - ce(vb) if kind == 'ce' else 100 * (mv(va) - mv(vb)))
    return out


def sf_ci90(x):                               # invert the two one-sided exact sign-flip tests at 5 percent, by bisection
    pats = list(itertools.product([-1, 1], repeat=len(x)))
    SX = [sum(a * b for a, b in zip(sg, x)) for sg in pats]; SG = [sum(sg) for sg in pats]; n_ = len(x); tot = sum(x)
    p_hi = lambda d: sum(1 for sx, sg in zip(SX, SG) if sx - d * sg >= tot - n_ * d - 1e-9) / len(pats)       # mean above d
    p_lo = lambda d: sum(1 for sx, sg in zip(SX, SG) if -(sx - d * sg) >= -(tot - n_ * d) - 1e-9) / len(pats)  # mean below d
    lo, hi = min(x) - 1.0, mv(x)
    for _ in range(70):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_hi(mid) <= 0.05 else (lo, mid)
    L_ = hi
    lo, hi = mv(x), max(x) + 1.0
    for _ in range(70):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if p_lo(mid) <= 0.05 else (mid, hi)
    return L_, lo


below = {w: {k for k in k21 if rw[w][k]['V_SF'] < rw[w][k]['b'] - 1e-12} for w in ['median'] + W21}
for w in W21:
    t = RI['rules']['B'][w]
    kd = [rw[w][k]['k_B'] - rw['median'][k]['k_B'] for k in k21]
    chk(f'v1.21 rule B {w}: same month', sum(d == 0 for d in kd), t['same_month'], tol=0.5)
    chk(f'v1.21 rule B {w}: earlier', sum(d < 0 for d in kd), t['earlier'], tol=0.5)
    chk(f'v1.21 rule B {w}: later', sum(d > 0 for d in kd), t['later'], tol=0.5)
    ar, cd = sdiff(w, 'median', 'B', 'ar'), sdiff(w, 'median', 'B', 'ce')
    chk(f'v1.21 rule B {w}: mean value vs median', mv(ar), t['ar_mean_pp'], tol=1e-6)
    chk(f'v1.21 rule B {w}: CE vs median', mv(cd), t['ce_mean_pp'], tol=1e-6)
    chk(f'v1.21 rule B {w}: p (mean value)', signflip1(ar), t['ar_p'], tol=1e-9)
    chk(f'v1.21 rule B {w}: p (CE)', signflip1(cd), t['ce_p'], tol=1e-9)
    lo_, hi_ = sf_ci90(ar)
    chk(f'v1.21 rule B {w}: 90% interval, low', lo_, t['ar_ci90'][0], tol=1e-6)
    chk(f'v1.21 rule B {w}: 90% interval, high', hi_, t['ar_ci90'][1], tol=1e-6)
    chk(f'v1.21 rule B {w}: CE by season (Table S6)', max(abs(a - RI['rules']['B'][w]['ce_by_season'][str(s_)]) for a, s_ in zip(cd, S)), 0.0, tol=1e-6)
    tf = RI['rules']['SF'][w]
    chk(f'v1.21 safety first {w}: below cost', len(below[w]), tf['below_cost'], tol=0.5)
    chk(f'v1.21 safety first {w}: Rs per 40 kg vs median', mv([(rw[w][k]['V_SF'] - rw['median'][k]['V_SF']) * rw[w][k]['p_may'] for k in k21]), tf['gain_rs'], tol=1e-4)
    chk(f'v1.21 safety first {w}: mean value vs median', mv(sdiff(w, 'median', 'SF', 'ar')), tf['ar_mean_pp'], tol=1e-6)
chk('v1.21 safety first: median below cost', len(below['median']), RI['rules']['SF']['median']['below_cost'], tol=0.5)
chk('v1.21 safety first: median below cost in 2025', sum(k[1] == 2025 for k in below['median']), RI['rules']['SF']['median']['below_cost_by_season']['2025'], tol=0.5)
chk('v1.21 safety first: recal and pr36 below cost in the same market-seasons', len(below['recal'] ^ below['pr36']), 0, tol=0.5)
chk('v1.21 safety first: recal below cost only where the median was', len(below['recal'] - below['median']), 0, tol=0.5)
chk('v1.21 safety first: sales below cost avoided by recal', len(below['median'] - below['recal']), 7, tol=0.5)
chk('v1.21 safety first: of them in 2025', sum(k[1] == 2025 for k in below['median'] - below['recal']), 5, tol=0.5)
m25 = [rw['median'][k] for k in k21 if k[1] == 2025]
chk('v1.21 2025: cost above the May price, lowest (%)', 100 * (min(r['b'] for r in m25) - 1), RI['sf_2025']['cost_over_may_pct_min'], tol=1e-6)
chk('v1.21 2025: cost above the May price, highest (%)', 100 * (max(r['b'] for r in m25) - 1), RI['sf_2025']['cost_over_may_pct_max'], tol=1e-6)
chk('v1.21 2025: point advice sold in May (markets)', sum(r['k_SF'] == 0 for r in m25), RI['sf_2025']['median_sold_in_may'], tol=0.5)
chk('v1.21 recal minus median = H1, plan reading (by season)', max(abs(a - b) for a, b in zip(sdiff('recal', 'median', 'B', 'ar'), d_pl)), 0.0, tol=1e-5)
chk('v1.21 recal minus median = H1, CE reading (by season)', max(abs(a - b) for a, b in zip(sdiff('recal', 'median', 'B', 'ce'), d_ce)), 0.0, tol=1e-5)
for a_, b_ in [('recal', 'pr36'), ('recal', 'pr'), ('pr36', 'pr')]:
    x = sdiff(a_, b_, 'B', 'ce')
    chk(f'v1.21 rule B {a_} - {b_}: CE', mv(x), RI['contrasts'][f'B|{a_} - {b_}']['ce_mean_pp'], tol=1e-6)
    chk(f'v1.21 rule B {a_} - {b_}: p', signflip1(x), RI['contrasts'][f'B|{a_} - {b_}']['ce_p'], tol=1e-9)

# (b) the direction of every difference between point and probabilistic advice (decision_boundary.py), from the points file
dirs = defaultdict(lambda: [0, 0, 0]); nneg = nmon = 0
with gzip.open(B + 'decision_boundary_points.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['gamma'] != '2':
            continue
        nmon += 1; dl, wd = float(r['delta']), float(r['wedge']); nneg += wd < 0
        if r['disagree'] != 'True':
            continue
        earlier = r['point_sells'] == 'False' and r['prob_sells'] == 'True'
        assert earlier == (0 < dl <= wd + 1e-12) or (not earlier and wd < dl <= 0 + 1e-12)
        for g_ in ['all', r['model'], 'reg|' + r['regime']]:
            dirs[g_][0] += 1; dirs[g_][1] += earlier; dirs[g_][2] += not earlier
DG = N['decision_boundary']['direction_gamma2']
for g_, key in [('all', DG['all']), ('ens+R', DG['ens+R'])] + [(f'reg|{k}', v) for k, v in DG['all_by_regime'].items()]:
    chk(f'v1.21 directions {g_}: differing months', dirs[g_][0], key['n'], tol=0.5)
    chk(f'v1.21 directions {g_}: probabilistic sold earlier', dirs[g_][1], key['earlier'], tol=0.5)
    chk(f'v1.21 directions {g_}: probabilistic waited', dirs[g_][2], key['later'], tol=0.5)
chk('v1.21 decision months at gamma 2', nmon, DG['n_months'], tol=0.5)
chk('v1.21 months with a negative wedge', nneg, DG['n_negative_wedge'], tol=0.5)

# (c) how well the forecasts predicted the support price's payment (guarantee_payment_errors.py): at the floor finally set,
# rebuilt from Section 8's rows, the support prices and the May prices; at the floor known, from the script's rows
GE = N['guarantee_errors']; MAIN21 = GE['main_model']; PJ = ['wfp_wheat_Lahore', 'wfp_wheat_Multan']
Lsp = {int(r['harvest_year']): float(r['support_price_rs40']) for r in csv.DictReader(open(R + 'data/compiled/support_prices.csv')) if r['support_price_rs40'] not in ('', 'nan')}
mayp = {}
for r in csv.DictReader(open(R + 'data/derived/colab_panel.csv')):
    if r['unique_id'] in PJ and r['ds'][5:7] == '05' and r['y'] not in ('', 'nan'):
        mayp[(r['unique_id'], int(r['ds'][:4]))] = float(r['y'])
HV = [s_ for s_ in range(2013, 2027) if s_ in Lsp]
chk('v1.21 payments: harvests with a support price', len(HV), 13, tol=0.5)


def past_share(s_):                           # earlier harvests from 2007 on, both cities: average share paid and frequency
    xs = [(max(Lsp[s2] - mayp[(a, s2)], 0) / Lsp[s2], float(mayp[(a, s2)] < Lsp[s2])) for s2 in range(2007, s_) if s2 in Lsp for a in PJ if (a, s2) in mayp]
    return mv([x[0] for x in xs]), mv([x[1] for x in xs])


def summ(rows):                               # rows: dicts with y, below, dist, median, mean, zero, past, p, p_past, season
    o = {'n': len(rows), 'n_paid': sum(r['y'] > 0 for r in rows), 'mean_paid': mv([r['y'] for r in rows])}
    for m_ in ['dist', 'median', 'mean', 'zero', 'past']:
        o[m_] = math.sqrt(mv([(r[m_] - r['y']) ** 2 for r in rows]))
    o['brier'] = mv([(r['p'] - r['below']) ** 2 for r in rows]); o['brier_past'] = mv([(r['p_past'] - r['below']) ** 2 for r in rows])
    fr = mv([r['below'] for r in rows]); o['brier_in'] = mv([(fr - r['below']) ** 2 for r in rows])
    full = o['dist'] < o['median']; o['flips'] = []
    for s_ in sorted({r['season'] for r in rows}):
        k = [r for r in rows if r['season'] != s_]
        if (math.sqrt(mv([(r['dist'] - r['y']) ** 2 for r in k])) < math.sqrt(mv([(r['median'] - r['y']) ** 2 for r in k]))) != full:
            o['flips'].append(s_)
    return o


sv = defaultdict(list); pdev = 0.0
for r in csv.DictReader(open(B + 'support_price_value_rows.csv')):
    s_ = int(r['season'])
    if r['unique_id'] not in PJ or s_ not in HV:
        continue
    K, pm = float(r['L']), mayp[(r['unique_id'], s_)]
    pdev = max(pdev, abs(K - Lsp[s_]) + abs(pm - float(r['may_price'])))
    sh, fq = past_share(s_)
    sv[(r['model'], r['lead'])].append(dict(season=s_, y=max(K - pm, 0), below=float(pm < K), dist=float(r['payment_rs']), median=max(K - float(r['median']), 0),
                                         mean=max(K - float(r['EP']), 0), zero=0.0, past=K * sh, p=float(r['p_below']) / 100, p_past=fq))
chk('v1.21 payments: support and May prices match Section 8', pdev, 0.0, tol=1e-6)
for lead, flips in [('aug', [2026]), ('nov', [2026]), ('apr', [2024])]:
    o, t = summ(sv[(MAIN21, lead)]), GE['tables'][f'final|{MAIN21}|punjab|{lead}']
    chk(f'v1.21 payments {lead}, floor set: city-harvests', o['n'], t['n'], tol=0.5)
    chk(f'v1.21 payments {lead}, floor set: paid', o['n_paid'], t['n_paid'], tol=0.5)
    chk(f'v1.21 payments {lead}, floor set: mean paid', o['mean_paid'], t['mean_paid'], tol=1e-6)
    for m_ in ['dist', 'median', 'mean', 'zero', 'past']:
        chk(f'v1.21 payments {lead}, floor set: RMSE {m_}', o[m_], t[m_]['rmse'], tol=0.05)       # Section 8 rows keep 6 significant digits
    chk(f'v1.21 payments {lead}, floor set: Brier', o['brier'], t['brier']['model'], tol=1e-4)
    chk(f'v1.21 payments {lead}, floor set: Brier, earlier harvests', o['brier_past'], t['brier']['constant_past'], tol=1e-6)
    chk(f'v1.21 payments {lead}, floor set: Brier, in sample', o['brier_in'], t['brier']['constant_in_sample'], tol=1e-9)
    chk(f'v1.21 payments {lead}, floor set: leave-one-out reversal', int(o['flips'] == flips), 1, tol=0.5)
chk('v1.21 payments aug, floor set, without recalibration: RMSE dist', summ(sv[('m5_nofloor', 'aug')])['dist'], GE['tables']['final|m5_nofloor|punjab|aug']['dist']['rmse'], tol=0.05)
gk = defaultdict(list); kdev = 0
for r in csv.DictReader(open(B + 'guarantee_payment_errors_rows.csv')):
    if r['strike'] != 'known' or r['model'] != MAIN21 or r['unique_id'] not in PJ:
        continue
    s_, lead, K = int(r['season']), r['lead'], float(r['K'])
    if s_ < 2024:
        kdev += abs(K - (Lsp[s_ - 1] if lead in ('aug', 'nov') else Lsp[s_]))
    pm = mayp[(r['unique_id'], s_)]
    gk[lead].append(dict(season=s_, y=max(K - pm, 0), below=float(pm < K), **{m_: float(r[m_]) for m_ in ['dist', 'median', 'mean', 'zero', 'past', 'p', 'p_past']}))
chk('v1.21 payments, floor known before 2024: last harvest in Aug and Nov, own in April', kdev, 0.0, tol=1e-9)
for lead in ['aug', 'nov', 'apr']:
    o, t = summ(gk[lead]), GE['tables'][f'known|{MAIN21}|punjab|{lead}']
    chk(f'v1.21 payments {lead}, floor known: city-harvests', o['n'], t['n'], tol=0.5)
    for m_ in ['dist', 'median', 'past']:
        chk(f'v1.21 payments {lead}, floor known: RMSE {m_}', o[m_], t[m_]['rmse'], tol=0.05)
    chk(f'v1.21 payments {lead}, floor known: Brier', o['brier'], t['brier']['model'], tol=1e-4)
    chk(f'v1.21 payments {lead}, floor known: Brier, earlier harvests', o['brier_past'], t['brier']['constant_past'], tol=1e-4)

# (d) the 2026 decisions at the registration cutoff (results/prospective_2026_registration.json)
reg = json.load(open(B + 'prospective_2026_registration.json'))
st = defaultdict(lambda: [0, 0])
for r in reg['status']:
    st[f"{r['model']}|{r['form']}"][r['status'] != 'sold'] += 1
for key in ['ens+R|prob', 'ens+R|point', 'm5|prob', 'sarima|prob']:
    chk(f'v1.21 2026 status {key}: sold', st[key][0], N['prospective_2026_status'][key]['sold'], tol=0.5)
    chk(f'v1.21 2026 status {key}: open', st[key][1], N['prospective_2026_status'][key]['open'], tol=0.5)
chk('v1.21 2026 status: decisions recorded', len(reg['status']), N['prospective_2026_status_n'], tol=0.5)

# ---- v1.22: checks added after an outside review of v1.21 (all exploratory results)
# (a) the main comparison, computed a second time from the models' forecasts by second_chain.py (no shared code)
SC = json.load(open(B + 'second_chain.json')); RP, SA = N['risk_pair'], N['sf_audit']['variants']
chk('v1.22 second program: sales that differ', SC['different'], 0, tol=0.5)
chk('v1.22 second program: sales compared', SC['sales_compared'], 6 * 60 * 3, tol=0.5)
for a_, b_, t in [('pr36', 'recal', RP['pr36 - recal']['mean']), ('pr', 'recal', RP['pr - recal']['mean'])]:
    o = SC['contrasts'][f'{a_} - {b_}']
    chk(f'v1.22 {a_} - {b_}: mean', o['mean'], t['mean'], tol=1e-6)
    chk(f'v1.22 {a_} - {b_}: interval, low', o['interval_90'][0], t['ci90'][0], tol=1e-5)
    chk(f'v1.22 {a_} - {b_}: interval, high', o['interval_90'][1], t['ci90'][1], tol=1e-5)
    chk(f'v1.22 {a_} - {b_}: seasons up / down', 100 * o['seasons_up'] + o['seasons_down'], 100 * t['positive'] + t['negative'], tol=0.5)
for w in ['median'] + W21:
    chk(f'v1.22 {w}: below cost, own fallback', SC['below_cost_own_and_shared_fallback'][w][0], SA['main|roy'][w]['below'], tol=0.5)
    chk(f'v1.22 {w}: below cost, shared fallback', SC['below_cost_own_and_shared_fallback'][w][1], SA['main|median'][w]['below'], tol=0.5)
for w in ['mean', 'pr', 'pr36', 'raw']:
    chk(f'v1.22 {w} - recal (Table 4)', SC['contrasts'][f'{w} - recal']['mean'], N['risk_vs_recal'][w]['mean'], tol=1e-6)
for w in ['median'] + W21:
    for mine, theirs in (('quantile_score', 'quantile score, all'), ('lower_tail', 'quantile score, lower tail'), ('upper_tail', 'quantile score, upper tail'), ('brier_below_cost', 'Brier score, sale below cost')):
        chk(f'v1.22 {w}: {theirs}', SC['scores'][w][mine], N['risk_scores']['scores'][w][theirs], tol=1e-5)
    chk(f'v1.22 {w}: CRPS of the shortfall', SC['scores'][w]['crps_shortfall_pct'], N['risk_scores']['scores'][w]['CRPS of the shortfall, percent of the May price'], tol=1e-4)
sc_ = defaultdict(dict)
for r in csv.DictReader(open(B + 'risk_scores_by_season.csv')):
    sc_[(r['score'], r['way'])][int(r['season'])] = float(r['value'])
for lab_ in sorted({k[0] for k in sc_}):
    for w in ['median'] + [z for z in W21 if z != 'recal']:
        chk(f'v1.22 {lab_}: {w} - recal, mean of 13 seasons', sum(sc_[(lab_, w)][s_] - sc_[(lab_, 'recal')][s_] for s_ in range(2013, 2026)) / 13, N['risk_scores']['minus recal'][f'{lab_}|{w}']['mean'], tol=1e-6)
# (b) other windows, risk aversion and decisions a month before the sale, from the rows of risk_pair.py
rp = defaultdict(dict)
for r in csv.DictReader(open(B + 'risk_pair_rows.csv')):
    rp[(r['way'], r['timing'], int(float(r['gamma'])))][(r['unique_id'], int(r['season']))] = (float(r['V']), int(float(r['k'])))
def pdiff(a_, b_, timing='base', g=2):
    A, C = rp[(a_, timing, g)], rp[(b_, timing, g)]
    return [100 * (mv([A[k][0] for k in A if k[1] == s_]) - mv([C[k][0] for k in C if k[1] == s_])) for s_ in S]
for w in ['pr24', 'pr36', 'pr48', 'pr60', 'pr']:
    chk(f'v1.22 {w} - recal: mean by window', mv(pdiff(w, 'recal')), RP['stress'][f'window {w}|{w} - recal']['mean'], tol=1e-5)
for g in (0, 1, 4):
    for w in ['pr24', 'pr36', 'pr48', 'pr60', 'pr']:
        chk(f'v1.22 {w} - recal: gamma {g}', mv(pdiff(w, 'recal', g=g)), RP['stress'][f'gamma {g}|{w} - recal']['mean'], tol=1e-5)
chk('v1.22 pr36 - recal: a month earlier', mv(pdiff('pr36', 'recal', 'lag')), RP['stress']['one-month lag|pr36 - recal']['mean'], tol=1e-5)
chk('v1.22 one number per waiting time: same month as recent errors', sum(rp[('mark36', 'base', 2)][k][1] == rp[('pr36', 'base', 2)][k][1] for k in rp[('pr36', 'base', 2)]), 60, tol=0.5)
x = [v for v, s_ in zip(pdiff('pr36', 'recal'), S) if s_ != 2025]
chk('v1.22 pr36 - recal: without 2025', mv(x), RP['pr36 - recal']['mean']['without_2025'], tol=1e-5)
# (c) the safety-first rule under other costs, and the size of the shortfalls
sa = defaultdict(list)
for r in csv.DictReader(open(B + 'safety_first_audit_rows.csv')):
    sa[(f"{r['setting']}|{r['fallback']}", r['way'])].append((float(r['V']), float(r['b']), float(r['p_may']), r['sold_in_fallback'] == 'True'))
for v_ in ['cost +10%|roy', 'cost +10%|median', 'cost -10%|roy', 'without land rent|roy', 'main|sell']:
    for w in ['median', 'recal', 'pr36']:
        chk(f'v1.22 below cost, {v_}, {w}', sum(a < b - 1e-12 for a, b, _, _ in sa[(v_, w)]), SA[v_][w]['below'], tol=0.5)
for w in ['median', 'recal', 'pr36']:
    sh = [(b - a) * p_ for a, b, p_, _ in sa[('main|roy', w)] if a < b - 1e-12]
    chk(f'v1.22 shortfall over all sales, Rs, {w}', sum(sh) / 60, SA['main|roy'][w]['shortfall_all_rs'], tol=1e-3)
    chk(f'v1.22 shortfall of failed sales, Rs, {w}', mv(sh), SA['main|roy'][w]['shortfall_failed_rs'], tol=1e-3)
chk('v1.22 median: failed sales made in the fallback', sum(a < b - 1e-12 and f_ for a, b, _, f_ in sa[('main|roy', 'median')]), SA['main|roy']['median']['sold_in_fallback'], tol=0.5)
# (d) repeated prices, from the price panel
pan = defaultdict(dict)
for r in csv.DictReader(open(R + 'data/derived/colab_panel.csv')):
    pan[r['unique_id']][int(r['ds'][:4]) * 12 + int(r['ds'][5:7]) - 1] = float(r['y'])
MS = N['data_audit']['market_seasons']; rep = {}
for u_, s_ in rp[('median', 'base', 2)]:
    t0 = s_ * 12 + 4; rep[(u_, s_)] = [k for k in range(9) if pan[u_][t0 + k] == pan[u_].get(t0 + k - 1)]
sw = [k for k in rep if rp[('median', 'base', 2)][k][1] != rp[('recal', 'base', 2)][k][1]]
chk('v1.22 market-seasons with a repeated price', sum(bool(v) for v in rep.values()), MS['with_repeats'], tol=0.5)
chk('v1.22 switches with a repeated price', sum(bool(rep[k]) for k in sw), MS['h1_switches_with_repeats'], tol=0.5)
chk('v1.22 switches sold in a repeated month', sum(any(rp[(w, 'base', 2)][k][1] in rep[k] for w in ('median', 'recal')) for k in sw), MS['h1_switches_sold_in_repeated_month'], tol=0.5)
chk('v1.22 repeats, all primary months', sum(pan[u_][t] == pan[u_].get(t - 1) for u_ in pan if u_ in {k[0] for k in rep} for t in pan[u_]), sum(v['repeated'] for k, v in N['data_audit']['panel'].items() if k in {q[0] for q in rep}), tol=0.5)
# (e) misses by side and lead, from the scored rows (the PIT value is below 0.1 or above 0.9)
cv = defaultdict(lambda: [0, 0, 0])
with gzip.open(B + 'scored_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['model'] == 'ens+R' and r['tier'] == 'primary' and r['masked'] == 'False' and r['o'] >= '2013-04' and r['y']:
            h_ = int(r['h']); c_ = cv['1-3' if h_ <= 3 else '4-6' if h_ <= 6 else '7-12']; p_ = float(r['pit'])
            c_[0] += 1; c_[1] += p_ < 0.1 - 1e-9; c_[2] += p_ > 0.9 + 1e-9
CB = {r['leads']: r for r in N['coverage_by_side'] if r['model'] == 'ens+R'}
for l_ in ['1-3', '4-6', '7-12']:
    chk(f'v1.22 ens+R misses below, {l_} months', 100 * cv[l_][1] / cv[l_][0], CB[l_]['below_pct'], tol=0.06)
    chk(f'v1.22 ens+R misses above, {l_} months', 100 * cv[l_][2] / cv[l_][0], CB[l_]['above_pct'], tol=0.06)
# (f) what followed the switches
fu = list(csv.DictReader(open(B + 'switch_followup.csv')))
for w in ('recal', 'pr36'):
    d, t = [r for r in fu if r['compared'] == w], N['theory_checks']['followup'][w]
    chk(f'v1.22 follow-up {w}: splits', len(d), t['splits'], tol=0.5)
    chk(f'v1.22 follow-up {w}: sold as planned', sum(r['aimed_for'] == r['sold'] for r in d), t['sold_as_planned'], tol=0.5)
    chk(f'v1.22 follow-up {w}: waiting paid', sum(float(r['realized_gain_pp']) > 0 for r in d), t['waiting_paid'], tol=0.5)
    chk(f'v1.22 follow-up {w}: expected gain', mv([float(r['expected_gain_pct']) for r in d]), t['mean_expected_gain_pct'], tol=1e-3)
    chk(f'v1.22 follow-up {w}: realized gain', mv([float(r['realized_gain_pp']) for r in d]), t['mean_realized_gain_pp'], tol=1e-3)
# (g) the two worked decisions, with plain arithmetic from the panel and the policy rate
for c in N['worked_decisions']:
    u_ = 'wfp_wheat_' + c['market']; t0 = c['season'] * 12 + 4; r_ = c['policy_rate_pct'] / 100 + 0.05
    t1 = int(c['issued'][:4]) * 12 + int(c['issued'][5:7]) - 1; w0 = t1 - t0
    nt = lambda P, k: (P * 0.997 ** k - 0.003 * k * pan[u_][t0]) / (1 + r_) ** (k / 12)
    chk(f"v1.22 worked {c['season']}: selling now", nt(pan[u_][t1], w0), c['sell_now']['net_value'], tol=0.05)
    for i, q_ in enumerate(c['later']):
        chk(f"v1.22 worked {c['season']}: median value, {q_['month']}", nt(q_['median_price'], w0 + 1 + i), q_['median_value'], tol=0.05)
        chk(f"v1.22 worked {c['season']}: price that followed, {q_['month']}", pan[u_][t1 + 1 + i], q_['actual_price'], tol=0.05)
# (h) payment forecasts on the city-harvests that both floors share, and their mean absolute errors
gd = defaultdict(list)
for r in csv.DictReader(open(B + 'guarantee_diagnostics_rows.csv')):
    gd[(r['strike'], r['lead'])].append(r)
GD = N['guarantee_diagnostics']; rm = lambda rs, w: math.sqrt(mv([(float(r[w]) - float(r['y'])) ** 2 for r in rs])); ma = lambda rs, w: mv([abs(float(r[w]) - float(r['y'])) for r in rs])
shared = {(r['unique_id'], r['season']) for r in gd[('known', 'aug')]}
f24 = [r for r in gd[('final', 'aug')] if (r['unique_id'], r['season']) in shared]
chk('v1.22 payments: shared city-harvests', len(f24), 24, tol=0.5)
for w in ('dist', 'median', 'recent'):
    chk(f'v1.22 payments, 24 shared rows, final floor: RMSE {w}', rm(f24, w), GD['final|aug, 24 shared rows'][w]['rmse'], tol=0.05)
    chk(f'v1.22 payments, April: MAE {w}', ma(gd[('final', 'apr')], w), GD['final|apr'][w]['mae'], tol=0.05)
    for l_ in ('aug', 'nov', 'apr'):
        chk(f'v1.22 payments, {l_}: RMSE {w}', rm(gd[('final', l_)], w), GD[f'final|{l_}'][w]['rmse'], tol=0.05)
z = [(int(r['season']), float(r['y']) ** 2) for r in gd[('final', 'aug')]]
chk('v1.22 payments: share of 2024 in the error of no payment (%)', 100 * sum(v for s_, v in z if s_ == 2024) / sum(v for _, v in z), GD['final|aug']['zero']['top_harvests']['2024'], tol=0.01)
# (i) the world-price gain: concentration, placebo ranks, resampled pull
h6 = [sce('m5', 'prob', s_) - sce('sarima', 'prob', s_) for s_ in S]; WP = N['world_price_checks']
chk('v1.22 H6: share of 2022 and 2025 (%)', 100 * (h6[9] + h6[12]) / sum(h6), WP['concentration']['two_year_share_pct'], tol=1e-3)
chk('v1.22 H6: mean without them', (sum(h6) - h6[9] - h6[12]) / 11, WP['concentration']['mean_without'], tol=1e-4)
pl = [(r['family'], int(r['shift_months']), float(r['h6_stat'])) for r in csv.DictReader(open(B + 'placebo_world_price.csv'))]
for fam in ('pkr', 'usd'):
    for name, sel in (('all shifts', lambda m: True), ('whole years', lambda m: m % 12 == 0)):
        v = [x_ for f_, m_, x_ in pl if f_ == fam and sel(m_)]; t = WP['placebos'][f'{fam}|{name}']
        chk(f'v1.22 placebos {fam}, {name}: rank of the real series', 1 + sum(x_ >= sum(h6) / 13 - 1e-9 for x_ in v), t['rank_of_real'], tol=0.5)
        chk(f'v1.22 placebos {fam}, {name}: p', (1 + sum(x_ >= sum(h6) / 13 - 1e-9 for x_ in v)) / (1 + len(v)), t['p'], tol=1e-6)
bt = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(B + 'pull_bootstrap.csv')):
    if r['draw'] not in ('-1', 'stored', 'point'):
        bt[r['draw']][int(r['season'])].append((float(r['V']), float(r['V_sarima'])))
hb = sorted(sum(ce([a for a, _ in d[s_]]) - ce([b for _, b in d[s_]]) for s_ in S) / 13 for d in bt.values() if len(d) == 13)
pc = lambda v, p_: (lambda i: v[int(i)] + (i - int(i)) * (v[min(int(i) + 1, len(v) - 1)] - v[int(i)]))(p_ * (len(v) - 1))
print('   resampled pull: draws', len(hb))
for p_, key in ((0.05, 'h6_p5'), (0.5, 'h6_p50'), (0.95, 'h6_p95')):
    chk(f'v1.22 resampled pull: {key}', pc(hb, p_), WP['pull'][key], tol=0.02)
# (j) near ties: waiting must promise at least 1 percent more than selling (from the second program's functions)
import second_chain as SCM                                      # shares no code with the main scripts
def tie_rule(way, m, s_, t_):
    may = SCM.month(f'{s_}-05'); r = SCM.policy[may] + 0.05; p0 = SCM.price[(m, may)]
    for k in range(8):
        now = SCM.price[(m, may + k)] / p0; v = float(SCM.net(now, k, r))
        best = max(1 / float((1 / SCM.net(now * SCM.ratios(way, m, may + k, j - k), j, r).clip(min=1e-6)).mean()) for j in range(k + 1, 9))
        if v * (1 + t_) >= best:
            return k, v
    return 8, float(SCM.net(SCM.price[(m, may + 8)] / p0, 8, r))
cells = [(u_.replace('wfp_wheat_', ''), s_) for u_, s_ in rep]
tr = {w: {c: tie_rule(w, *c, 0.01) for c in cells} for w in ('median', 'recal', 'pr36')}
NT = N['theory_checks']['near_ties']['1 percent']
sd = lambda a_, b_: [100 * (mv([tr[a_][c][1] for c in cells if c[1] == s_]) - mv([tr[b_][c][1] for c in cells if c[1] == s_])) for s_ in S]
chk('v1.22 1 percent threshold: same month, median and distribution', sum(tr['median'][c][0] == tr['recal'][c][0] for c in cells), NT['recal_median_same'], tol=0.5)
chk('v1.22 1 percent threshold: H1', mv(sd('recal', 'median')), NT['recal - median']['mean'], tol=1e-4)
chk('v1.22 1 percent threshold: recent errors minus distribution', mv(sd('pr36', 'recal')), NT['pr36 - recal']['mean'], tol=1e-4)

# (k) convergence of the maximum-likelihood fits under the two processor settings, counted again from the rows
cf = {}
with open(B + 'convergence_fits.csv') as f_:
    for r in csv.DictReader(f_):
        cf.setdefault(r['model'], {}).setdefault(r['setting'], {})[(r['series'], r['refit'])] = r
for m_, d in sorted(cf.items()):
    a_, b_, C = d['paper'], d['other'], N['convergence'][m_]
    chk(f'v1.22 convergence, {m_}: fits', len(a_), C['fits'], tol=0.5)
    chk(f'v1.22 convergence, {m_}: converged, paper setting', sum(r['converged'] == 'True' for r in a_.values()), C['converged_paper'], tol=0.5)
    chk(f'v1.22 convergence, {m_}: converged, other setting', sum(r['converged'] == 'True' for r in b_.values()), C['converged_other'], tol=0.5)
    chk(f'v1.22 convergence, {m_}: largest gap in log-likelihood', max(abs(float(a_[k_]['llf']) - float(b_[k_]['llf'])) for k_ in a_), C['llf_gap_max'], tol=1e-4)

# ================================================================ v1.23: the checks after the review of v1.22
import itertools
# (a) whose advice changed the sale, from the rows of risk_pair.py
AC = N['accounting']; M3, D3, R3 = (rp[(w, 'base', 2)] for w in ('median', 'recal', 'pr36')); nmk = {s_: sum(k[1] == s_ for k in M3) for s_ in S}; pat = defaultdict(list)
for k in M3:
    a_, b_, c_ = M3[k][1], D3[k][1], R3[k][1]
    pat['all the same' if a_ == b_ == c_ else 'only the recent errors' if a_ == b_ else 'only the distribution' if a_ == c_ else 'both together' if b_ == c_ else 'all three differ'].append(k)
for name, t in AC['patterns'].items():
    chk(f'v1.23 pattern {name}: sales', len(pat[name]), t['cases'], tol=0.5)
    for lab, A_, C_ in (('r_minus_d', R3, D3), ('d_minus_m', D3, M3), ('r_minus_m', R3, M3)):
        chk(f'v1.23 pattern {name}: {lab}', sum(100 * (A_[k][0] - C_[k][0]) / 13 / nmk[k[1]] for k in pat[name]), t[lab], tol=1e-4)
for lab, A_, C_ in (('r_minus_d', R3, D3), ('d_minus_m', D3, M3)):
    d = [(100 * (A_[k][0] - C_[k][0]), A_[k][1] - C_[k][1]) for k in M3 if A_[k][1] != C_[k][1]]
    chk(f'v1.23 {lab}: changed sales better / worse', 100 * sum(v > 1e-6 for v, _ in d) + sum(v < -1e-6 for v, _ in d), 100 * AC[lab]['sales']['better'] + AC[lab]['sales']['worse'], tol=0.5)
    chk(f'v1.23 {lab}: later / earlier', 100 * sum(z_ > 0 for _, z_ in d) + sum(z_ < 0 for _, z_ in d), 100 * AC[lab]['sales']['later'] + AC[lab]['sales']['earlier'], tol=0.5)
    y_ = [mv([100 * (A_[k][0] - C_[k][0]) for k in A_ if k[1] == s_]) for s_ in S]
    chk(f'v1.23 {lab}: harvests better / worse', 100 * sum(v > 1e-6 for v in y_) + sum(v < -1e-6 for v in y_), 100 * AC[lab]['seasons']['better'] + AC[lab]['seasons']['worse'], tol=0.5)
# (b) one and two harvests left out
for lab, w1, w2 in (('d_minus_m', 'recal', 'median'), ('r_minus_d', 'pr36', 'recal'), ('r_minus_m', 'pr36', 'median')):
    y_ = pdiff(w1, w2)
    for n_ in (1, 2):
        z = sorted((mv([v for v, s_ in zip(y_, S) if s_ not in out]), out) for out in itertools.combinations(S, n_)); t = AC['influence'][lab][f'without {n_}']
        chk(f'v1.23 {lab} without {n_}: lowest', z[0][0], t['lowest'], tol=1e-5); chk(f'v1.23 {lab} without {n_}: highest', z[-1][0], t['highest'], tol=1e-5)
        chk(f'v1.23 {lab} without {n_}: which harvests', sum(z[0][1]) * 1e4 + sum(z[-1][1]), sum(t['lowest_without']) * 1e4 + sum(t['highest_without']), tol=0.5)
        chk(f'v1.23 {lab} without {n_}: same sign', sum(v * mv(y_) > 0 for v, _ in z), t['same_sign'], tol=0.5)
# (c) error windows without 2025, and how many different months they give
for w in ['pr24', 'pr36', 'pr48', 'pr60', 'pr']:
    chk(f'v1.23 window {w}: without 2025', mv([v for v, s_ in zip(pdiff(w, 'recal'), S) if s_ != 2025]), AC['windows'][w]['without_2025'], tol=1e-5)
    chk(f'v1.23 window {w}: sales that differ', sum(rp[(w, 'base', 2)][k][1] != D3[k][1] for k in D3), AC['windows'][w]['differ'], tol=0.5)
nw = [len({rp[(w, 'base', 2)][k][1] for w in ['pr24', 'pr36', 'pr48', 'pr60', 'pr']}) for k in D3]
for j_, t in AC['windows']['different sale months among the five windows'].items():
    chk(f'v1.23 windows: sales with {j_} different month(s)', nw.count(int(j_)), t, tol=0.5)
# (d) the split of the 24- and the 36-month rules in 2025, with the functions of the second program
def pool_(o, h, new_, old_):
    return sorted(x for a, b, x in SCM.errors[h] if b <= o and a <= o - new_ and (old_ is None or a > o - old_))
def centered(e):
    n_ = len(e); mid = (e[(n_ - 1) // 2] + e[n_ // 2]) / 2
    return SCM.np.array([e[int(p_ * (n_ - 1))] + (p_ * (n_ - 1) - int(p_ * (n_ - 1))) * (e[min(int(p_ * (n_ - 1)) + 1, n_ - 1)] - e[int(p_ * (n_ - 1))]) - mid for p_ in SCM.LEVELS])
MON = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']
for m_ in ('Lahore', 'Multan'):
    t = AC['split'][m_]; k0 = MON.index(t['month']); may = SCM.month('2025-05'); r_ = SCM.policy[may] + 0.05; now = SCM.price[(m_, may + k0)] / SCM.price[(m_, may)]
    chk(f'v1.23 split {m_}: selling now', float(SCM.net(now, k0, r_)), t['median']['sell_now'], tol=1e-6)
    for lab, a_, b_ in (('errors of 24 months', 0, 24), ('errors of 36 months', 0, 36), ('only the 12 extra months', 24, 36), ('all past errors', 0, None)):
        v = [1 / float((1 / SCM.net(now * SCM.np.exp(SCM.hundred(SCM.Q[(m_, may + k0, j - k0)][9] + centered(pool_(may + k0, j - k0, a_, b_)))), j, r_).clip(min=1e-6)).mean()) for j in range(k0 + 1, 9)]
        chk(f'v1.23 split {m_}, {lab}: best value of waiting', max(v), t[lab]['best_wait'], tol=1e-5)
        e = pool_(may + k0, MON.index(t['common_month']) - k0, a_, b_); chk(f'v1.23 split {m_}, {lab}: errors', len(e), t[lab]['errors'], tol=0.5)
    v = [1 / float((1 / SCM.net(now * SCM.ratios('recal', m_, may + k0, j - k0), j, r_).clip(min=1e-6)).mean()) for j in range(k0 + 1, 9)]; chk(f'v1.23 split {m_}, distribution: best value of waiting', max(v), t['distribution']['best_wait'], tol=1e-5)
# (e) protection and proceeds under the safety-first rule
sq = {}
for r in csv.DictReader(open(B + 'safety_first_audit_rows.csv')):
    if r['setting'] == 'main':
        sq[(r['fallback'], r['way'], r['unique_id'], int(r['season']))] = (float(r['V']), float(r['b']), float(r['p_may']), int(float(r['k'])))
for lab, fb in (('own', 'roy'), ('shared', 'median')):
    for per, keep in (('all', S), ('without 2025', [s_ for s_ in S if s_ != 2025])):
        t = N['safety_proceeds'][lab][per]; cells_ = [k for k in M3 if k[1] in keep]
        for w in ('median', 'recal', 'pr36'):
            f_ = [(sq[(fb, w, *k)][1] - sq[(fb, w, *k)][0]) * sq[(fb, w, *k)][2] for k in cells_ if sq[(fb, w, *k)][0] < sq[(fb, w, *k)][1] - 1e-12]
            chk(f'v1.23 {lab} fallback, {per}, {w}: sales below cost', len(f_), t['ways'][w]['below'], tol=0.5); chk(f'v1.23 {lab} fallback, {per}, {w}: shortfall over all sales', sum(f_) / len(cells_), t['ways'][w]['shortfall_all'], tol=1e-3)
            chk(f'v1.23 {lab} fallback, {per}, {w}: shortfall of these sales', mv(f_), t['ways'][w]['shortfall_failed'], tol=1e-3)
        for c, w1, w2 in (('d_minus_m', 'recal', 'median'), ('r_minus_m', 'pr36', 'median'), ('r_minus_d', 'pr36', 'recal')):
            dv = {k: sq[(fb, w1, *k)][0] - sq[(fb, w2, *k)][0] for k in cells_}; rs = {k: dv[k] * sq[(fb, w1, *k)][2] for k in cells_}
            chk(f'v1.23 {lab} fallback, {per}, {c}: rupees', mv(list(rs.values())), t[c]['rupees'], tol=1e-3)
            chk(f'v1.23 {lab} fallback, {per}, {c}: rupees, equal harvests', mv([mv([v for k, v in rs.items() if k[1] == s_]) for s_ in keep]), t[c]['rupees_equal_seasons'], tol=1e-3)
            y_ = [mv([100 * v for k, v in dv.items() if k[1] == s_]) for s_ in keep]; chk(f'v1.23 {lab} fallback, {per}, {c}: points, equal harvests', mv(y_), t[c]['points_equal_seasons'], tol=1e-4)
            ch = [k for k in cells_ if sq[(fb, w1, *k)][3] != sq[(fb, w2, *k)][3]]; chk(f'v1.23 {lab} fallback, {per}, {c}: different months, better', 100 * len(ch) + sum(dv[k] > 1e-8 for k in ch), 100 * t[c]['different_months'] + t[c]['better'], tol=0.5)
            if per == 'all':
                SCM.PAT = SCM.np.array(list(itertools.product([1.0, -1.0], repeat=13))); iv = SCM.interval(y_); chk(f'v1.23 {lab} fallback, {c}: interval, lower end', iv[0], t[c]['points_ci90'][0], tol=2e-3); chk(f'v1.23 {lab} fallback, {c}: interval, upper end', iv[1], t[c]['points_ci90'][1], tol=2e-3)
# (f) scores on the forecasts that a sale could use, with the second program's quantiles
def quant(way, m, o, h):
    q = SCM.Q[(m, o, h)]; med = q[9]
    return SCM.np.full(19, med) if way == 'median' else med + SCM.factor[(m, o, h)] * (q - med) if way == 'recal' else q if way == 'raw' else med + spm(o, h, None if way == 'pr' else 36)
_sp = {}
def spm(o, h, w):
    if (o, h, w) not in _sp:
        _sp[(o, h, w)] = SCM.spread(o, h, w)
    return _sp[(o, h, w)]
tau_ = SCM.np.array(SCM.LEVELS); qloss = lambda q, y: float((200 * SCM.np.where(y >= q, tau_ * (y - q), (tau_ - 1) * (y - q))).mean())
grid = [(m, s_, k, h) for m, s_ in cells for k in range(8) for h in range(1, 9 - k)]; MSC = N['matched_scores']['decision grid']['ways']; gs = {}
for w in ('median', 'recal', 'pr36', 'pr', 'raw'):
    z = gs[w] = {g_: qloss(quant(w, g_[0], SCM.month(f'{g_[1]}-05') + g_[2], g_[3]), SCM.outcome(g_[0], SCM.month(f'{g_[1]}-05') + g_[2], g_[3])) for g_ in grid}
    chk(f'v1.23 decision grid, {w}: forecasts', len(z), MSC[w]['forecasts'], tol=0.5); chk(f'v1.23 decision grid, {w}: score', mv(list(z.values())), MSC[w]['mean'], tol=1e-3)
    chk(f'v1.23 decision grid, {w}: mean of the harvests', mv([mv([v for g_, v in z.items() if g_[1] == s_]) for s_ in S]), MSC[w]['season_mean'], tol=1e-3)
    for lab, a_, b_ in (('1-3', 1, 3), ('4-6', 4, 6), ('7-12', 7, 12)):
        chk(f'v1.23 decision grid, {w}: leads {lab}', mv([v for g_, v in z.items() if a_ <= g_[3] <= b_]), MSC[w][f'lead {lab}'], tol=1e-3)
seas_ = set(cells)
for w in ('median', 'recal', 'pr36'):
    z = [qloss(quant(w, *k), SCM.outcome(*k)) for k in SCM.Q if SCM.month('2013-04') <= k[1] <= SCM.month('2026-03') and (k[0], (k[1] - 3) // 12) in seas_ and SCM.outcome(*k) is not None]
    chk(f'v1.23 completed harvests, {w}: forecasts', len(z), N['matched_scores']['completed seasons']['ways'][w]['forecasts'], tol=0.5); chk(f'v1.23 completed harvests, {w}: score', mv(z), N['matched_scores']['completed seasons']['ways'][w]['mean'], tol=1e-3)
# (g) actions in all 480 decision months, the error of Equation 7 where they differ, and the screen for the ensemble
act = {}; cut_ = N['theory_checks']['screen']['cut_by_season']
for m, s_ in cells:
    may = SCM.month(f'{s_}-05'); r_ = SCM.policy[may] + 0.05
    for k in range(8):
        now = SCM.price[(m, may + k)] / SCM.price[(m, may)]; v0 = math.log(max(float(SCM.net(now, k, r_)), 1e-6)); mm, cc, aa, rr = [], [], [], []
        for j in range(k + 1, 9):
            med_ = math.log(float(SCM.net(now * math.exp(SCM.Q[(m, may + k, j - k)][9]), j, r_))); z = SCM.np.log(SCM.net(now * SCM.ratios('recal', m, may + k, j - k), j, r_).clip(min=1e-6))
            mm.append(med_); cc.append(-math.log(float(SCM.np.exp(-z).mean()))); aa.append(med_ - float(z.mean()) + float(z.var()) / 2)
            rr.append(-math.log(float((1 / SCM.net(now * SCM.ratios('pr36', m, may + k, j - k), j, r_).clip(min=1e-6)).mean())))
        j_ = cc.index(max(cc)); i_ = mm.index(max(mm)); e36 = spm(may + k, i_ + 1, 36)
        act[(m, s_, k)] = dict(median=v0 >= max(mm), recal=v0 >= max(cc), pr36=v0 >= max(rr), approx=v0 >= max(a - b for a, b in zip(mm, aa)), err=100 * abs(aa[j_] - (mm[j_] - cc[j_])), gain=100 * (math.exp(max(mm) - v0) - 1), z=abs(max(mm) - v0) / float(e36[17] - e36[1]))
sale = lambda f_: {c: next((k for k in range(8) if f_(act[(*c, k)], c)), 8) for c in cells}
SE = N['switch_errors']['recalibrated ensemble']; dif = [v['err'] for v in act.values() if v['median'] != v['recal']]; alike = [v['err'] for v in act.values() if v['median'] == v['recal']]
chk('v1.23 Equation 7: months in which the advice differs', len(dif), SE['act differently']['months'], tol=0.5); chk('v1.23 Equation 7: median error there', pc(sorted(dif), 0.5), SE['act differently']['median'], tol=1e-5)
chk('v1.23 Equation 7: largest error there', max(dif), SE['act differently']['largest'], tol=1e-4); chk('v1.23 Equation 7: largest error elsewhere', max(alike), SE['act alike']['largest'], tol=1e-4)
k_ex, k_ap, k_me = sale(lambda v, c: v['recal']), sale(lambda v, c: v['approx']), sale(lambda v, c: v['median'])
chk('v1.23 Equation 7: sale months that the approximation changes', sum(k_ex[c] != k_ap[c] for c in cells), SE['sales']['approximation changes the sale month'], tol=0.5)
MD = N['matched_scores']['decision months']; sc480 = {w: {(m, s_, k): mv([gs[w][(m, s_, k, h)] for h in range(1, 9 - k)]) for m, s_, k in act} for w in ('median', 'recal', 'pr36')}
for lab, f_ in (('distribution and median act differently', lambda v: v['median'] != v['recal']), ('recent errors and distribution act differently', lambda v: v['pr36'] != v['recal']), ('best gain within 1 percent', lambda v: abs(v['gain']) <= 1), ('best gain beyond 3 percent', lambda v: abs(v['gain']) > 3)):
    ks = [k for k, v in act.items() if f_(v)]; chk(f'v1.23 {lab}: months', len(ks), MD[lab]['months'], tol=0.5)
    for w in ('median', 'recal', 'pr36'):
        chk(f'v1.23 {lab}: score of {w}', mv([sc480[w][k] for k in ks]), MD[lab][w], tol=2e-3)
scr = {k: v for k, v in act.items() if k[1] >= 2016}; flg = {k: v['z'] <= cut_[str(k[1])] + 1e-9 for k, v in scr.items()}; SP = N['screen_payoff']['recalibrated ensemble']; late_ = [c for c in cells if c[1] >= 2016]
chk('v1.23 screen, ensemble: decision months', len(scr), SP['decision months'], tol=0.5); chk('v1.23 screen, ensemble: flagged', sum(flg.values()), SP['flagged'], tol=0.5)
ks_ = {c: next((k for k in range(8) if act[(*c, k)]['recal' if flg[(*c, k)] else 'median']), 8) for c in late_}
chk('v1.23 screen, ensemble: sales that differ from the distribution', sum(ks_[c] != k_ex[c] for c in late_), SP['sale month differs from the distribution'], tol=0.5)
chk('v1.23 screen, ensemble: sales on which median and distribution differ', sum(k_me[c] != k_ex[c] for c in late_), SP['median differs from the distribution'], tol=0.5)
# (h) the guarantee's payment in three parts
for l_ in ('aug', 'nov', 'apr'):
    t = N['guarantee_parts'][l_]; rs = gd[('final', l_)]; hit = [r for r in rs if float(r['y']) > 0]; chk(f'v1.23 guarantee, {l_}: shortfalls', len(hit), t['shortfalls'], tol=0.5); chk(f'v1.23 guarantee, {l_}: actual size', mv([float(r['y']) for r in hit]), t['actual_size'], tol=1e-3)
    for lab, a_, b_ in (('distribution', 'dist', 'p'), ('recent errors', 'recent', 'p_recent')):
        o = t[lab]; ok_ = [r for r in hit if float(r[b_]) > 0]; sz = [float(r[a_]) / float(r[b_]) for r in ok_]
        chk(f'v1.23 guarantee, {l_}, {lab}: mean chance', mv([float(r[b_]) for r in rs]), o['mean_chance'], tol=1e-4); chk(f'v1.23 guarantee, {l_}, {lab}: Brier score', mv([(float(r[b_]) - (float(r['y']) > 0)) ** 2 for r in rs]), o['brier'], tol=1e-4)
        chk(f'v1.23 guarantee, {l_}, {lab}: mean size', mv(sz), o['mean_size'], tol=0.05); chk(f'v1.23 guarantee, {l_}, {lab}: RMSE of the size', math.sqrt(mv([(a - float(r['y'])) ** 2 for a, r in zip(sz, ok_)])), o['size_rmse'], tol=0.05)
        chk(f'v1.23 guarantee, {l_}, {lab}: chance when it fell short', mv([float(r[b_]) for r in hit]), o['mean_chance_when_it_fell_short'], tol=1e-4)
        chk(f'v1.23 guarantee, {l_}, {lab}: RMSE without the largest harvest', math.sqrt(mv([(float(r[a_]) - float(r['y'])) ** 2 for r in rs if int(r['season']) != o['largest_harvest']])), o['payment_rmse_without_it'], tol=0.05)
# (i) the gap to the world price in May, from the panel, and what M5 did in each harvest
wld = {SCM.month(r['month']): float(r['world_hrw_rs40']) for r in csv.DictReader(open(R + 'data/derived/monthly_panel.csv')) if r['world_hrw_rs40']}
prim = sorted({k[0] for k in M3}); g_ = {}
for u_, s_ in M3:
    o = s_ * 12 + 4; ga = {t: math.log(pan[u_][t] / wld[t - 1]) for t in pan[u_] if t - 1 in wld}; av = mv([v for t, v in ga.items() if t < o]); g_[(u_, s_)] = (ga[o] - av, ga[o])
GH = {int(r['season']): r for r in N['gap_by_harvest']['rows']}
rowk = defaultdict(dict)
with gzip.open(B + 'decisions_v3_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['model'] in ('m5', 'sarima') and r['form'] == 'prob' and r['gamma'] == '2' and r['rule'] == 'B' and r['costs'] == 'base' and r['kbar'] == '8' and r['unique_id'] in prim and 2013 <= int(r['season']) <= 2025:
            rowk[r['model']][(r['unique_id'], int(r['season']))] = int(float(r['k']))
for s_ in S:
    ks = [k for k in g_ if k[1] == s_]; chk(f'v1.23 gap in May {s_} (log)', mv([g_[k][0] for k in ks]), GH[s_]['gap_log'], tol=2e-3); chk(f'v1.23 plain gap in May {s_} (%)', 100 * (math.exp(mv([g_[k][1] for k in ks])) - 1), GH[s_]['plain_gap_pct'], tol=0.3)
    chk(f'v1.23 M5 later / earlier in {s_}', 10 * sum(rowk['m5'][k] > rowk['sarima'][k] for k in ks) + sum(rowk['m5'][k] < rowk['sarima'][k] for k in ks), 10 * GH[s_]['m5_later'] + GH[s_]['m5_earlier'], tol=0.5)
    chk(f'v1.23 M5 - SARIMA in {s_}', sce('m5', 'prob', s_) - sce('sarima', 'prob', s_), GH[s_]['gain'], tol=1e-4)
# (j) the wholesale row of 2024-25 against the WFP price of the same city and month
imp = {(r['unique_id'], SCM.month(r['ds'])) for r in csv.DictReader(open(R + 'data/derived/panel_flags.csv')) if r['imputed'] == 'True'}; q1, q2 = [], []
for r in csv.DictReader(open(R + 'data/derived/pbs_wholesale_wheat.csv')):
    u_, t = 'wfp_wheat_' + r['market'], SCM.month(r['month'])
    if r['market'] in ('Lahore', 'Multan', 'Peshawar') and r['rs40'] and SCM.month('2021-07') <= t <= SCM.month('2025-06') and t in pan[u_] and (u_, t) not in imp:
        (q2 if t >= SCM.month('2024-07') else q1).append(float(r['rs40']) / pan[u_][t])
UC = N['unit_check']['ratio of the official to the WFP price']
for lab, v in (('before July 2024, as printed', q1), ('from July 2024, as printed', [2.5 * x for x in q2]), ('from July 2024, divided by 2.5', q2)):
    chk(f'v1.23 official to WFP price, {lab}: pairs', len(v), UC[lab]['pairs'], tol=0.5)
    for n_, x in (('mean', mv(v)), ('lowest', min(v)), ('highest', max(v))):
        chk(f'v1.23 official to WFP price, {lab}: {n_}', x, UC[lab][n_], tol=1e-4)
# (k) the threshold of 2 percent, and the traced decision
tr = {w: {c: tie_rule(w, *c, 0.02) for c in cells} for w in ('median', 'recal', 'pr36')}; NT = N['decision_trace']['thresholds']['2 percent']
chk('v1.23 2 percent threshold: sales that differ', sum(tr['median'][c][0] != tr['recal'][c][0] for c in cells), NT['distribution and median differ'], tol=0.5); chk('v1.23 2 percent threshold: H1', mv(sd('recal', 'median')), NT['H1'], tol=1e-4); chk('v1.23 2 percent threshold: recent errors minus distribution', mv(sd('pr36', 'recal')), NT['recent - distribution'], tol=1e-4)
DT = N['decision_trace']['trace']; o = SCM.month(DT['origin']); chk('v1.23 trace: recalibration factor', SCM.factor[('Multan', o, 1)], DT['recalibration_factor'], tol=1e-3); chk('v1.23 trace: world price', wld[SCM.month(DT['world_price_month'])], DT['world_price_rs'], tol=0.01)
for h in (1, 6):
    e = [(a, b) for a, b, _ in SCM.errors[h] if b <= o and a > o - 36]; t = DT['recent_errors'][f'lead {h}']; chk(f'v1.23 trace: recent errors at lead {h}', len(e), t['errors'], tol=0.5); chk(f'v1.23 trace: last outcome used at lead {h}', max(b for _, b in e), SCM.month(t['last_outcome']), tol=0.5)

# ================================================================ v1.24: the checks after the review of v1.23
import types
# (a) the waiting threshold, sale by sale, with the functions of the second program
TT = N['threshold_trace']; PAT13 = SCM.np.array(list(itertools.product([1.0, -1.0], repeat=13))); stored_t = {(r['threshold_pct'], r['way'], r['market'], int(r['season'])): (int(r['k']), float(r['V'])) for r in csv.DictReader(open(B + 'threshold_sales.csv'))}
base_t = {}
for g_ in (0.0, 0.25, 0.5, 1.0, 2.0):
    tr = {w: {c: tie_rule(w, *c, g_ / 100) for c in cells} for w in ('median', 'recal', 'pr36')}; base_t = base_t or tr; T_ = TT['all 60 sales'][f'{g_:g} percent']
    chk(f'v1.24 threshold {g_:g}: sale months that differ from the stored ones', sum(tr[w][c][0] != stored_t[(next(k[0] for k in stored_t if float(k[0]) == g_), w, *c)][0] for w in tr for c in cells), 0, tol=0.5)
    for lab, w in (('M', 'median'), ('D', 'recal'), ('R', 'pr36')):
        chk(f'v1.24 threshold {g_:g}: sales of {lab} that change', sum(tr[w][c][0] != base_t[w][c][0] for c in cells), T_['changed against no threshold'][w], tol=0.5)
    x_ = sd('pr36', 'recal'); chk(f'v1.24 threshold {g_:g}: R - D', mv(x_), T_['R - D']['mean'], tol=1e-4); chk(f'v1.24 threshold {g_:g}: sales in which R and D differ', sum(tr['pr36'][c][0] != tr['recal'][c][0] for c in cells), T_['R - D']['sales that differ'], tol=0.5)
    SCM.PAT = PAT13; iv = SCM.interval([v if abs(v) > 1e-6 else 0.0 for v in x_]); chk(f'v1.24 threshold {g_:g}: interval, lower end', iv[0], T_['R - D']['ci90'][0], tol=2e-3); chk(f'v1.24 threshold {g_:g}: interval, upper end', iv[1], T_['R - D']['ci90'][1], tol=2e-3)
    part = {c: 100 * (tr['pr36'][c][1] - tr['recal'][c][1]) / 13 / sum(d[1] == c[1] for d in cells) for c in cells}; two = part[('Lahore', 2025)] + part[('Multan', 2025)]
    chk(f'v1.24 threshold {g_:g}: Lahore and Multan 2025', two, T_['R - D']['from Lahore and Multan 2025'], tol=1e-5); chk(f'v1.24 threshold {g_:g}: other harvests', sum(v for c, v in part.items() if c[1] != 2025), T_['R - D']['from all other harvests'], tol=1e-4)
    top = max((c for c in cells if c not in (('Lahore', 2025), ('Multan', 2025))), key=lambda c: abs(part[c])); st_ = next(z for z in T_['R - D']['largest single sales'] if (z['market'], z['season']) not in (('Lahore', 2025), ('Multan', 2025)))
    chk(f'v1.24 threshold {g_:g}: largest other sale ({top[0]} {top[1]})', part[top], st_['contribution'] if (st_['market'], st_['season']) == top else float('nan'), tol=1e-5)
for m_ in ('Lahore', 'Multan'):
    may = SCM.month('2025-05'); r_ = SCM.policy[may] + 0.05
    for w in ('median', 'recal', 'pr36'):
        for mon, o in TT['2025'][m_]['promised gain from waiting (percent)'][w].items():
            k_ = MON.index(mon); now = SCM.price[(m_, may + k_)] / SCM.price[(m_, may)]
            best = max(1 / float((1 / SCM.net(now * SCM.ratios(w, m_, may + k_, j - k_), j, r_).clip(min=1e-6)).mean()) for j in range(k_ + 1, 9))
            chk(f'v1.24 {m_} {mon} 2025, {w}: promised gain from waiting (%)', 100 * (best / float(SCM.net(now, k_, r_)) - 1), o['gain'], tol=2e-3)
# (b) the safety-first differences in rupees, harvests weighted equally, with their intervals
for lab, fb in (('own', 'roy'), ('shared', 'median')):
    for per, keep in (('all', S), ('without 2025', [s_ for s_ in S if s_ != 2025])):
        SCM.PAT = SCM.np.array(list(itertools.product([1.0, -1.0], repeat=len(keep))))
        for c, w1, w2 in (('d_minus_m', 'recal', 'median'), ('r_minus_m', 'pr36', 'median'), ('r_minus_d', 'pr36', 'recal')):
            y_ = [mv([(sq[(fb, w1, *k)][0] - sq[(fb, w2, *k)][0]) * sq[(fb, w1, *k)][2] for k in M3 if k[1] == s_]) for s_ in keep]; iv = SCM.interval([v if abs(v) > 1e-4 else 0.0 for v in y_]); t = N['safety_proceeds'][lab][per][c]['rupees_ci90']
            chk(f'v1.24 {lab} fallback, {per}, {c}: rupee interval, lower end', iv[0], t[0], tol=0.05); chk(f'v1.24 {lab} fallback, {per}, {c}: rupee interval, upper end', iv[1], t[1], tol=0.05)
# (c) the seven-model ensemble rebuilt by the second program (the same source with another set of models)
src = open(SCM.__file__, encoding='utf8').read(); e11 = "ELEVEN = {'snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5'}"; assert src.count(e11) == 1 and src.count('len(v) == 11') == 1
SC7 = types.ModuleType('second_chain_seven'); SC7.__file__ = SCM.__file__; exec(compile(src.replace(e11, "ELEVEN = {'snaive', 'm0', 'sarima', 'ets', 'msar', 'lgbm', 'qrf'}").replace('len(v) == 11', 'len(v) == 7'), 'second_chain_seven', 'exec'), SC7.__dict__)
K7 = {w: {c: SC7.monthly_rule(w, *c) for c in cells} for w in ('median', 'recal', 'pr36')}; K11 = {w: {c: SCM.monthly_rule(w, *c) for c in cells} for w in K7}; MSJ = N['model_sets']; col = {'M': 'median', 'D': 'recal', 'R': 'pr36'}
rows7 = {(r['market'], int(r['season'])): r for r in csv.DictReader(open(B + 'model_sets_sales.csv'))}
chk('v1.24 seven models: sale months that differ from the stored ones', sum(MON[K7[w][c][0]] != rows7[c][f'{n_}_seven'] for n_, w in col.items() for c in cells), 0, tol=0.5)
sy = lambda K_, a_, b_: [100 * (mv([K_[a_][c][1] for c in cells if c[1] == s_]) - mv([K_[b_][c][1] for c in cells if c[1] == s_])) for s_ in S]
SCM.PAT = PAT13
for lab, a_, b_ in (('R - D', 'pr36', 'recal'), ('D - M', 'recal', 'median'), ('R - M', 'pr36', 'median')):
    y7, y11 = sy(K7, a_, b_), sy(K11, a_, b_); t = MSJ['contrasts']['seven'][lab]; chk(f'v1.24 seven models, {lab}', mv(y7), t['mean'], tol=1e-4); chk(f'v1.24 seven models, {lab}: sales that differ', sum(K7[a_][c][0] != K7[b_][c][0] for c in cells), t['sales that differ'], tol=0.5)
    d = [p_ - q_ if abs(p_ - q_) > 1e-6 else 0.0 for p_, q_ in zip(y7, y11)]; t = MSJ['seven less eleven'][lab]; iv = SCM.interval(d); chk(f'v1.24 seven less eleven, {lab}', mv(d), t['mean'], tol=1e-4); chk(f'v1.24 seven less eleven, {lab}: lower end', iv[0], t['ci90'][0], tol=2e-3); chk(f'v1.24 seven less eleven, {lab}: upper end', iv[1], t['ci90'][1], tol=2e-3)
    for s_, v in zip(S, d):
        chk(f'v1.24 seven less eleven, {lab}, {s_}', v, t['by_season'][str(s_)], tol=1e-4)
for n_, w in col.items():
    t = MSJ['sales that change']['seven against eleven'][n_]; chk(f'v1.24 sales of {n_} that change', sum(K7[w][c][0] != K11[w][c][0] for c in cells), t['changed'], tol=0.5); chk(f'v1.24 sales of {n_} that move later', sum(K7[w][c][0] > K11[w][c][0] for c in cells), t['later'], tol=0.5)
q7 = {w: [] for w in ('median', 'recal', 'pr36')}; sp7 = {}
for (m_, o, h), q in SC7.Q.items():
    y = SC7.outcome(m_, o, h)
    if y is None or o < SCM.month('2013-04'):
        continue
    if (o, h) not in sp7:
        sp7[(o, h)] = SC7.spread(o, h, 36)
    for w, f_ in (('median', SCM.np.full(19, q[9])), ('recal', q[9] + SC7.factor[(m_, o, h)] * (q - q[9])), ('pr36', q[9] + sp7[(o, h)])):
        q7[w].append(qloss(f_, y) / 100)
for w, v in q7.items():
    chk(f'v1.24 seven models: quantile score, {w}', mv(v), MSJ['scores']['seven'][w], tol=2e-5)
dif_ = [c for c in cells if abs((K7['pr36'][c][1] - K7['recal'][c][1]) - (K11['pr36'][c][1] - K11['recal'][c][1])) > 1e-8]; chk('v1.24 sales whose R - D differs between the sets', len(dif_), MSJ['change by sale']['sales whose R - D differs between the sets'], tol=0.5)
# (c2) the two sets that waited for the registration of the U.S. test (v1.26): nine models each, rebuilt by the second program
for set_, out_ in (('without the networks', ("'deepar', ", "'tft', ")), ('without the world-price models', ("'ecm', ", ", 'm5'"))):
    if set_ not in MSJ['contrasts']:
        continue
    e9 = e11
    for x_ in out_:
        assert e9.count(x_) == 1; e9 = e9.replace(x_, '')
    SC9 = types.ModuleType('second_chain_nine'); SC9.__file__ = SCM.__file__; exec(compile(src.replace(e11, e9).replace('len(v) == 11', 'len(v) == 9'), 'second_chain_nine', 'exec'), SC9.__dict__); assert len(SC9.ELEVEN) == 9
    K9 = {w: {c: SC9.monthly_rule(w, *c) for c in cells} for w in ('median', 'recal', 'pr36')}
    for lab, a_, b_ in (('R - D', 'pr36', 'recal'), ('D - M', 'recal', 'median'), ('R - M', 'pr36', 'median')):
        y9 = [v if abs(v) > 1e-6 else 0.0 for v in sy(K9, a_, b_)]; t = MSJ['contrasts'][set_][lab]; iv = SCM.interval(y9)
        chk(f'v1.26 {set_}, {lab}', mv(y9), t['mean'], tol=1e-4); chk(f'v1.26 {set_}, {lab}: lower end', iv[0], t['ci90'][0], tol=2e-3); chk(f'v1.26 {set_}, {lab}: upper end', iv[1], t['ci90'][1], tol=2e-3)
        chk(f'v1.26 {set_}, {lab}: sales that differ', sum(K9[a_][c][0] != K9[b_][c][0] for c in cells), t['sales that differ'], tol=0.5)
    for n_, w in col.items():
        t = MSJ['sales that change'][f'{set_} against eleven'][n_]; chk(f'v1.26 {set_}: sales of {n_} that change', sum(K9[w][c][0] != K11[w][c][0] for c in cells), t['changed'], tol=0.5); chk(f'v1.26 {set_}: sales of {n_} that move later', sum(K9[w][c][0] > K11[w][c][0] for c in cells), t['later'], tol=0.5)
    q9 = {w: [] for w in K9}; sp9 = {}
    for (m_, o, h), q in SC9.Q.items():
        y = SC9.outcome(m_, o, h)
        if y is None or o < SCM.month('2013-04'):
            continue
        if (o, h) not in sp9:
            sp9[(o, h)] = SC9.spread(o, h, 36)
        for w, f_ in (('median', SCM.np.full(19, q[9])), ('recal', q[9] + SC9.factor[(m_, o, h)] * (q - q[9])), ('pr36', q[9] + sp9[(o, h)])):
            q9[w].append(qloss(f_, y) / 100)
    for w, v in q9.items():
        chk(f'v1.26 {set_}: quantile score, {w}', mv(v), MSJ['scores'][set_][w], tol=2e-5)
# (d) the two networks without the corrected row: counts and means from the stored sales; the sales of one run from its forecasts
UN = N['unit_check_networks']; un = {}
for r in csv.DictReader(open(B + 'unit_check_networks_sales.csv')):
    un[(r['case'], int(r['seed']), r['way'], r['unique_id'].replace('wfp_wheat_', ''), int(r['season']))] = (int(r['k_B']), float(r['V_B']))
seeds_ = sorted({k[1] for k in un}); sm = lambda c_, z_, w: [mv([un[(c_, z_, w, *c)][1] for c in cells if c[1] == s_]) for s_ in S]
for z_ in seeds_:
    for w in ('median', 'recal', 'pr36'):
        chk(f'v1.24 networks, start {z_}: sales of {w} that change without the row', sum(un[('as used', z_, w, *c)][0] != un[('without the row', z_, w, *c)][0] for c in cells), UN['row left out against data as used, same seed'][f'seed {z_}']['changed sale months'][w], tol=0.5)
    for c_ in ('as used', 'without the row'):
        chk(f'v1.24 networks, start {z_}, {c_}: H1', 100 * mv([a - b for a, b in zip(sm(c_, z_, 'recal'), sm(c_, z_, 'median'))]), UN['runs'][f'{c_}|seed {z_}']['H1']['mean'], tol=1e-4)
        chk(f'v1.24 networks, start {z_}, {c_}: R - D', 100 * mv([a - b for a, b in zip(sm(c_, z_, 'pr36'), sm(c_, z_, 'recal'))]), UN['runs'][f'{c_}|seed {z_}']['recent errors - distribution']['mean'], tol=1e-4)
z_ = seeds_[0]; mem = {k: dict(v) for k, v in SCM.members.items()}
for r in SCM.rows(B + 'network_row_refits.csv.gz'):
    if r['case'] == 'as used' and int(r['seed']) == z_:
        m_, o = SCM.series[r['unique_id']], SCM.month(r['origin'])
        if (m_, o, int(r['h'])) in mem:
            mem[(m_, o, int(r['h']))][r['model']] = sorted(math.log(max(float(r[f'q{p_:.2f}']) / SCM.price[(m_, o)], 0.01)) for p_ in SCM.LEVELS)
cut_at = src.index('# ---- recalibration: before each origin'); SCN = types.ModuleType('second_chain_networks'); SCN.__file__ = SCM.__file__; exec(compile(src[:cut_at], 'part1', 'exec'), SCN.__dict__)
SCN.members = mem; SCN.Q = {k: SCM.np.mean([v[n_] for n_ in sorted(v)], axis=0) for k, v in mem.items() if len(v) == 11}; exec(compile(src[cut_at:], 'part2', 'exec'), SCN.__dict__)
chk(f'v1.24 networks, start {z_}, as used: sale months that differ from the stored ones', sum(SCN.monthly_rule(w, *c)[0] != un[('as used', z_, w, *c)][0] for w in ('median', 'recal', 'pr36') for c in cells), 0, tol=0.5)
M25 = UN['months of storage in the harvest of 2025']
chk('v1.24 networks: sale months of 2025 that differ from the stored ones', sum(un[(c_, z_, w, m_, 2025)][0] != M25[f'{c_}|seed {z_}'][w][m_] for c_ in ('as used', 'without the row') for z_ in seeds_ for w in ('median', 'recal', 'pr36') for m_ in ('Lahore', 'Multan', 'Karachi', 'Peshawar', 'Quetta')), 0, tol=0.5)
md_, low_, late_ = {}, 0, 0
for r in SCM.rows(B + 'network_row_refits.csv.gz'):
    o = SCM.month(r['origin']); md_[(r['model'], r['unique_id'], r['origin'], r['h'], r['case'], int(r['seed']))] = math.log(float(r['q0.50']))
    if min(float(r[f'q{p_:.2f}']) for p_ in SCM.LEVELS) < 0.01 * SCM.price[(SCM.series[r['unique_id']], o)]:
        low_ += 1; late_ += o + int(r['h']) <= SCM.month('2025-12')
chk('v1.24 networks: forecasts below 1 percent of the price', low_, UN['quantiles below 1 percent of the price of the origin month']['rows'], tol=0.5); chk('v1.24 networks: of these, known by December 2025', late_, 0, tol=0.5)
for mo_ in ('deepar', 'tft'):
    id_ = {k[1:4] for k in md_ if k[0] == mo_}
    x_ = sorted(100 * abs(md_[(mo_, *i, 'without the row', z_)] - md_[(mo_, *i, 'as used', z_)]) for i in id_ for z_ in seeds_); chk(f'v1.24 networks, {mo_}: change without the row (%)', (x_[len(x_) // 2 - 1] + x_[len(x_) // 2]) / 2, UN['change of the median forecast when the row is left out (percent)'][mo_]['median absolute'], tol=1e-5)
    x_ = sorted(100 * abs(md_[(mo_, *i, 'as used', a_)] - md_[(mo_, *i, 'as used', b_)]) for i in id_ for a_, b_ in itertools.combinations(seeds_, 2)); chk(f'v1.24 networks, {mo_}: change between two starts (%)', (x_[len(x_) // 2 - 1] + x_[len(x_) // 2]) / 2, UN['change of the median forecast between two seeds, data as used (percent)'][mo_]['median absolute'], tol=1e-5)
# (e) every headline number, opened again from its file
for r in csv.DictReader(open(R + 'docs/headline_numbers.csv', encoding='utf8')):
    v = json.load(open(R + r['file']))
    for p_ in r['entry'].split(' > '):
        v = v[int(p_)] if isinstance(v, list) else v[p_]
    shown = float(r['printed'].replace('−', '-').replace('+', '')); v = 100 * v if r['entry'].endswith('share_of_net_mean') else v
    chk(f"v1.24 headline number {r['printed']} ({r['what'][:60]})", round(float(len(v) if isinstance(v, dict) else v), len(r['printed'].split('.')[1]) if '.' in r['printed'] else 0), shown, tol=1e-9)      # a list of crops counts

# ---- v1.25: the two co-author computers
# (a) the 15 new trainings: the paper's program against the second program, run by run
DRF, S2N = N['deep_refits'], json.load(open(B + 'second_chain_networks.json')); single = [r for r in DRF['runs'] if '_seed' in r]
chk('v1.25 runs', len(single), 15, tol=0.5); chk('v1.25 refits without an error', len(DRF['errors']) + len(DRF['incomplete runs']), 0, tol=0.5)
chk('v1.25 second program: sales compared', S2N['sales_compared'], 18 * 3 * 60 * 3, tol=0.5); chk('v1.25 second program: sales that differ', S2N['different'], N['second_chain_networks']['different'], tol=0.5)
for r_, d in DRF['runs'].items():
    for lab in ('recal - median', 'pr36 - recal', 'pr36 - median'):
        a, b = S2N['runs'][r_][lab], d[lab]['mean']; chk(f'v1.25 {r_}, {lab}: mean', a['mean'], b['mean'], tol=1e-4)
        chk(f'v1.25 {r_}, {lab}: interval, lower end', a['interval_90'][0], b['ci90'][0], tol=2e-3); chk(f'v1.25 {r_}, {lab}: interval, upper end', a['interval_90'][1], b['ci90'][1], tol=2e-3)
    chk(f'v1.25 {r_}: without 2025', sum(v for s_, v in S2N['runs'][r_]['pr36 - recal']['by_season'].items() if s_ != '2025') / 12, d['pr36 - recal and 2025']['without 2025'], tol=1e-4)
    for w in ('median', 'recal', 'pr36'):
        for i_, lab in enumerate(('below cost, own fallback', 'below cost, shared fallback')):
            chk(f'v1.25 {r_}, {w}: {lab}', S2N['runs'][r_]['below cost, own and shared fallback'][w][i_], d[lab][w], tol=0.5)
ALLR = DRF['summary']['all']
for lab in ('recal - median', 'pr36 - recal', 'pr36 - median'):
    iv_ = [S2N['runs'][r_][lab]['interval_90'] for r_ in single]; me_ = [S2N['runs'][r_][lab]['mean'] for r_ in single]
    chk(f'v1.25 {lab}: runs whose interval contains zero', sum(a <= 0 <= b for a, b in iv_), ALLR[lab]['interval contains zero'], tol=0.5); chk(f'v1.25 {lab}: runs above zero', sum(a > 0 for a, b in iv_), ALLR[lab]['interval above zero'], tol=0.5)
    chk(f'v1.25 {lab}: lowest mean', min(me_), ALLR[lab]['mean'][0], tol=1e-4); chk(f'v1.25 {lab}: highest mean', max(me_), ALLR[lab]['mean'][1], tol=1e-4)
# (b) from the sale rows: changed sale months, same sale month, the two sales of 2025
drs = {(r['run'], r['way'], r['unique_id'].replace('wfp_wheat_', ''), int(r['season'])): (int(r['k_B']), float(r['V_B'])) for r in csv.DictReader(open(B + 'deep_refits_sales.csv'))}
for r_, d in DRF['runs'].items():
    for w in ('median', 'recal', 'pr36'):
        chk(f'v1.25 {r_}, {w}: sale months that differ from Table 4', sum(drs[(r_, w, *c)][0] != drs[('stored', w, *c)][0] for c in cells), d['sale months that differ from Table 4'][w], tol=0.5)
    for lab, a, b in (('recal - median', 'recal', 'median'), ('pr36 - recal', 'pr36', 'recal'), ('pr36 - median', 'pr36', 'median')):
        for s_ in S: chk(f'v1.25 {r_}, {lab}: harvest {s_}', S2N['runs'][r_][lab]['by_season'][str(s_)], d['by season'][lab][str(s_)], tol=1e-4)
        chk(f'v1.25 {r_}, {lab}: same sale month', sum(drs[(r_, a, *c)][0] == drs[(r_, b, *c)][0] for c in cells), d[lab]['same_month'], tol=0.5)
    chk(f'v1.25 {r_}: Lahore and Multan 2025', sum(100 * (drs[(r_, 'pr36', m_, 2025)][1] - drs[(r_, 'recal', m_, 2025)][1]) / 5 / 13 for m_ in ('Lahore', 'Multan')), d['pr36 - recal and 2025']['from Lahore and Multan 2025'], tol=1e-4)
for w in ('median', 'recal', 'pr36'):
    for m_ in ('Lahore', 'Multan', 'Karachi', 'Peshawar', 'Quetta'): chk(f'v1.25 runs in which {w} waits after May 2025 in {m_}', sum(drs[(r_, w, m_, 2025)][0] > 0 for r_ in single), ALLR['runs that wait in 2025'][w][m_], tol=0.5)
# (c) scores and coverage of the two networks and of the ensemble, from the raw files
import lzma
keys_ = [k for k in SCM.Q if k[1] >= SCM.month('2013-04') and SCM.outcome(*k) is not None]; tau_ = SCM.np.array(SCM.LEVELS); y_ = SCM.np.array([SCM.outcome(*k) for k in keys_]); pin_ = lambda q: float((2 * SCM.np.maximum(tau_ * (y_[:, None] - q), (tau_ - 1) * (y_[:, None] - q))).mean())
for r_ in single:
    raw_ = {}
    for r in csv.DictReader(lzma.open(B + f'deep_refits/{r_}.csv.xz', 'rt', newline='')):
        if r['unique_id'] in SCM.series:
            m_, o = SCM.series[r['unique_id']], SCM.month(r['origin']); raw_[(r['model'], m_, o, int(r['h']))] = sorted(math.log(max(float(r[f'q{p_:.2f}']) / SCM.price[(m_, o)], 0.01)) for p_ in SCM.LEVELS)
    for mo_ in ('deepar', 'tft'):
        q_ = SCM.np.array([raw_[(mo_, *k)] for k in keys_]); chk(f'v1.25 {r_}: score of {mo_}', pin_(q_), DRF['runs'][r_]['scores'][mo_], tol=1e-5)
        chk(f'v1.25 {r_}: coverage of {mo_}', float(((y_ >= q_[:, 1]) & (y_ <= q_[:, 17])).mean()), DRF['runs'][r_]['scores'][mo_ + ' coverage'], tol=1e-5)
# (d) the Apple computer: counts from the two number files, with separate code
RD_ = N['rerun_differences']; mf = os.path.join(B, '..', 'docs', 'rerun_apple_m1'); rj, mj = (json.loads(gzip.open(os.path.join(mf, f)).read()) for f in ('paper_numbers_reference.json.gz', 'paper_numbers_mac.json.gz'))
def walk(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b: yield from walk(a[k], b[k], path + (k,))
    elif isinstance(a, list) and isinstance(b, list):
        for i_, (x, y) in enumerate(zip(a, b)): yield from walk(x, y, path + (i_,))
    elif type(a) in (int, float) and type(b) in (int, float): yield path, a, b
W_ = list(walk(rj, mj)); chk('v1.25 Mac: numbers compared', len(W_), RD_['numbers']['compared'], tol=0.5)
close = lambda a, b, t: a == b or abs(a - b) <= t * max(abs(a), abs(b))
chk('v1.25 Mac: identical', sum(a == b or (a != a and b != b) for _, a, b in W_), RD_['numbers']['identical'], tol=0.5); chk('v1.25 Mac: within 1 percent', sum(close(a, b, 0.01) or (a != a and b != b) for _, a, b in W_), RD_['numbers']['within_1_percent'], tol=0.5)
def by_model(a, b, path=()):                                        # the same walk, but lists that hold the same models once each are paired by model, not by position
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b: yield from by_model(a[k], b[k], path + (k,))
    elif isinstance(a, list) and isinstance(b, list):
        na, nb = [[z.get('model') for z in x if isinstance(z, dict)] for x in (a, b)]
        if len(na) == len(a) == len(b) == len(set(na)) and None not in na and set(na) == set(nb): b = [b[nb.index(m_)] for m_ in na]
        for i_, (x, y) in enumerate(zip(a, b)): yield from by_model(x, y, path + (i_,))
    elif type(a) in (int, float) and type(b) in (int, float): yield path, a, b
last = lambda p_: [z for z in p_ if isinstance(z, str) and not z.isdigit()][-1]; ispv = lambda n_: 'p' in n_.replace('pvalue', 'p').split('_') and n_ not in ('p_below', 'mean_p', 'p_may_mean_rs') and not n_.endswith('lt_05')
pv_ = [(p_, a, b) for p_, a, b in by_model(rj, mj) if ispv(last(p_)) and 0 <= a <= 1 and 0 <= b <= 1]; cr_ = [z for z in pv_ if (z[1] < 0.05) != (z[2] < 0.05)]
chk('v1.25 Mac: p-values', len(pv_), RD_['p-values']['total'], tol=0.5); chk('v1.25 Mac: p-values on another side of 0.05', len(cr_), RD_['p-values']['on another side of 0.05'], tol=0.5); chk('v1.25 Mac: no longer below', sum(z[1] < 0.05 for z in cr_), RD_['p-values']['no longer below'], tol=0.5)
ck_ = [(a['p_m5s'], b['p_m5s']) for a, b in zip(rj['cash_credit']['cash'], mj['cash_credit']['cash'])]; chk('v1.25 Mac: cash needs, stored p below 0.05', sum(a < 0.05 for a, _ in ck_), sum(r['p stored'] < 0.05 for r in RD_['cash needs, M5 minus SARIMA']), tol=0.5); chk('v1.25 Mac: cash needs, Mac p below 0.05', sum(b < 0.05 for _, b in ck_), sum(r['p mac'] < 0.05 for r in RD_['cash needs, M5 minus SARIMA']), tol=0.5)
chk('v1.25 Mac: stored cash results are still those of the paper', max(abs(a['p_m5s'] - b['p_m5s']) for a, b in zip(rj['cash_credit']['cash'], N['cash_credit']['cash'])), 0, tol=1e-12)
for i_, r in enumerate(rj['fc']):
    d_ = sum(a != b for _, a, b in walk(r, mj['fc'][i_])) + sum(a != b for j_, q in enumerate(rj['prob_point_by_model']) if q['model'] in (r['model'], r['model'] + '+R') for _, a, b in walk(q, mj['prob_point_by_model'][j_])); chk(f"v1.25 Mac: numbers of {r['model']} that differ", d_, RD_['by model'][r['model']]['different'], tol=0.5)
mcs = lambda d: sorted(r['model'] for r in d['mcs_all'] if r['mcs_pvalue'] >= 0.1); chk('v1.25 Mac: models in one 90 percent confidence set only', len(set(mcs(rj)) ^ set(mcs(mj))), 0, tol=0.5)
# (e) the two settings of the reference computer: M5 minus SARIMA and the scores, by the second program
import second_chain_networks as SN
oth_ = {k: dict(v) for k, v in SCM.members.items()}
for k, m_, q in SN.read(B + 'other_kernel_forecasts.csv.gz'):
    if k in oth_ and m_ in oth_[k]: oth_[k][m_] = q
KK_ = N['theory_checks']['kernel']; k5_ = {}
for lab, M_ in (('stored', SCM.members), ('other', oth_)):
    sale_ = {}
    for mo_ in ('m5', 'sarima'):
        P_ = SN.program_with({k: {str(i): v[mo_] for i in range(11)} for k, v in M_.items() if mo_ in v}); sale_[mo_] = {c: P_.monthly_rule('raw', *c) for c in cells}
    d_ = [ce([sale_['m5'][c][1] for c in cells if c[1] == s_]) - ce([sale_['sarima'][c][1] for c in cells if c[1] == s_]) for s_ in S]; d_ = [x if abs(x) > 1e-6 else 0.0 for x in d_]; k5_[lab] = sale_
    r_ = KK_[lab]['m5 - sarima']; chk(f'v1.25 processor, {lab}: M5 minus SARIMA', mv(d_), r_['mean'], tol=1e-4); chk(f'v1.25 processor, {lab}: its p-value', SCM.flip_p(d_, 0), r_['p_greater'], tol=1e-9)
    for i_, e_ in enumerate(SCM.interval(d_)): chk(f"v1.25 processor, {lab}: its interval, {('lower', 'upper')[i_]} end", e_, r_['ci90'][i_], tol=2e-3)
    sc_ = SN.program_with(M_).scores(cells[:1])
    for w in ('median', 'raw', 'recal', 'pr', 'pr36'): chk(f'v1.25 processor, {lab}: score, {w}', sc_[w]['quantile_score'], KK_[lab]['scores'][w], tol=1e-6)
for mo_ in ('m5', 'sarima'): chk(f'v1.25 processor: sale months of {mo_} that change', sum(k5_['stored'][mo_][c][0] != k5_['other'][mo_][c][0] for c in cells), KK_['changed_sale_months_by_model'][mo_], tol=0.5)
for q_, i_ in (('mean', None), ('ci90', 0), ('ci90', 1), ('p_greater', None)):
    a_ = N['rerun_differences']['apple']['m5 - sarima'][q_]; b_ = KK_['other']['m5 - sarima'][q_]; chk(f'v1.25 processor: M5 minus SARIMA on the Mac equals the older routines, {q_}{i_ if i_ is not None else ""}', a_ if i_ is None else a_[i_], b_ if i_ is None else b_[i_], tol=1e-5)

# ---- v1.26: the registered U.S. test. The means, counts and shares again from the stored sales (external_us/results/us_rows.csv.gz) with plain
# Python; the intervals from the second program (external_us/check_us.py), which uses other random draws; the list of states from the downloads
import csv as csv_, gzip as gzip_, statistics as st_
UF_ = B + '../external_us/'; US_, UX_, UC_ = N['us_test'], N['us_extra'], N['check_us']; CR_ = ('wheat', 'corn', 'soybeans'); YR_ = range(1984, 2026); ur_ = {}
with gzip_.open(UF_ + 'results/us_rows.csv.gz', 'rt', newline='') as f_:
    for r in csv_.DictReader(f_):
        g_ = r['gamma'] and str(int(float(r['gamma']))); ur_.setdefault((r['forecaster'], r['rule'], r['variant'], g_, r['way']), {})[(r['crop'], r['unique_id'], int(r['season']))] = (float(r['V']), int(float(r['k'])), float(r['b']) if r['b'] else None, bool(r['fallback']) and float(r['fallback']) > 0.5)
main_us = lambda w, fc='ens': ur_[(fc, 'B', 'base', '2', w)]
def yearly_us(f_, crops=CR_, years=YR_):                                    # f_: value of every state-season; states of a crop first, then the crops
    d_ = {}
    for (c_, _, s_), v in f_.items(): d_.setdefault((s_, c_), []).append(v)
    return [sum(mv(d_[(s_, c_)]) for c_ in crops) / len(crops) for s_ in years]
def grouped_us(f_, stat, crops=CR_, years=YR_):                             # the same with another summary over the states
    d_ = {}
    for (c_, _, s_), v in f_.items(): d_.setdefault((s_, c_), []).append(v)
    return [sum(stat(d_[(s_, c_)]) for c_ in crops) / len(crops) for s_ in years]
def diff_us(a, b): assert a.keys() == b.keys(); return {k: 100 * (a[k][0] - b[k][0]) for k in a}
def row_us(lab, x, t, tol=1e-4):
    x = [0.0 if abs(v) < 1e-9 else v for v in x]; chk(f'v1.26 U.S., {lab}: mean', mv(x), t['mean'], tol=tol)
    for q_, v in (('median', st_.median(x)), ('sd', st_.stdev(x))): chk(f'v1.26 U.S., {lab}: {q_}', v, t[q_], tol=tol)
    for q_, v in (('positive', sum(z > 0 for z in x)), ('negative', sum(z < 0 for z in x)), ('zero', sum(z == 0 for z in x))): chk(f'v1.26 U.S., {lab}: years {q_}', v, t[q_], tol=0.5)
    return x
only_us = lambda f_, crops: {k: v for k, v in f_.items() if k[0] in crops}
for set_, crops in [('all crops', CR_)] + [(c_, (c_,)) for c_ in CR_]:
    J_ = US_[set_]; R_us = J_['robustness']; M_, D_, E_, A_us = [only_us(main_us(w), crops) for w in ('median', 'recal', 'pr36', 'pr')]; yy = lambda a, b, years=YR_: yearly_us(diff_us(a, b), crops, years)
    chk(f'v1.26 U.S., {set_}: state-seasons', len(M_), J_['state_seasons'], tol=0.5); chk(f'v1.26 U.S., {set_}: states', len({k[1] for k in M_}), sum(J_['states'].values()), tol=0.5)
    d_ = row_us(f'{set_}, main test', yy(E_, D_), J_['primary']); s1_ = row_us(f'{set_}, U1', yy(D_, M_), J_['secondary']['S1']); s2_ = row_us(f'{set_}, U2', yy(E_, A_us), J_['secondary']['S2'])
    lo_ = [(sum(d_) - v) / 41 for v in d_]; chk(f'v1.26 U.S., {set_}: lowest mean without one year', min(lo_), J_['primary']['leave_one_out']['min'], tol=1e-4); chk(f'v1.26 U.S., {set_}: highest mean without one year', max(lo_), J_['primary']['leave_one_out']['max'], tol=1e-4)
    l2_ = [(sum(d_) - d_[i_] - d_[j_]) / 40 for i_ in range(42) for j_ in range(i_)]; chk(f'v1.26 U.S., {set_}: lowest mean without two years', min(l2_), J_['primary']['leave_two_out']['min'], tol=1e-4); chk(f'v1.26 U.S., {set_}: highest mean without two years', max(l2_), J_['primary']['leave_two_out']['max'], tol=1e-4)
    for q_, f_ in (('same', lambda a, b: a == b), ('recent_earlier', lambda a, b: a < b), ('recent_later', lambda a, b: a > b)): chk(f'v1.26 U.S., {set_}: sales {q_}', sum(f_(E_[k][1], D_[k][1]) for k in E_), J_['primary']['timing'][q_], tol=0.5)
    for i_ in (0, 1): chk(f'v1.26 U.S., {set_}: combined interval, end {i_}', (min if i_ == 0 else max)(J_['primary']['ci90'][i_], J_['primary']['boot_t90'][i_]), J_['primary']['wide90'][i_], tol=1e-9); chk(f'v1.26 U.S., {set_}: break-even cost, end {i_}', -J_['primary']['wide90'][1 - i_], J_['primary']['break_even_extra_cost']['range'][i_], tol=1e-9)
    # other settings
    U2_ = lambda v: 1 - 1 / v; CE_ = lambda z: 100 * (1 / mv([1 / v for v in z])); val_ = lambda f_: {k: v[0] for k, v in f_.items()}
    PAIR_ = {'pr36 - recal': (E_, D_), 'recal - median': (D_, M_), 'pr36 - median': (E_, M_)}
    for lab, (a, b) in PAIR_.items():
        row_us(f'{set_}, base, {lab}', yy(a, b), R_us[f'base|{lab}']); row_us(f'{set_}, expected utility, {lab}', yearly_us({k: 100 * (U2_(a[k][0]) - U2_(b[k][0])) for k in a}, crops), R_us[f'expected utility, gamma 2|{lab}'])
        ce_a, ce_b = [grouped_us(val_(z), CE_, crops) for z in (a, b)]; row_us(f'{set_}, certainty equivalent, {lab}', [p_ - q_ for p_, q_ in zip(ce_a, ce_b)], R_us[f'certainty equivalent by season|{lab}'])
        for h_, yrs in (('harvests 1984-2004', range(1984, 2005)), ('harvests 2005-2025', range(2005, 2026))): row_us(f'{set_}, {h_}, {lab}', yy(a, b, yrs), R_us[f'{h_}|{lab}'])
        wa, wb = lab.split(' - ')
        for v_, key in ((('lag', '2'), 'one-month lag'), (('store2', '2'), 'storage cost doubled'), (('base', '0'), 'gamma 0'), (('base', '1'), 'gamma 1'), (('base', '4'), 'gamma 4')):
            row_us(f'{set_}, {key}, {lab}', yy(*[only_us(ur_[('ens', 'B', *v_, w)], crops) for w in (wa, wb)]), R_us[f'{key}|{lab}'])
    for n_ in ('24', '48', '60'):
        for o_ in ('recal', 'median'): row_us(f'{set_}, errors of {n_} months minus {o_}', yy(only_us(main_us('pr' + n_), crops), {'recal': D_, 'median': M_}[o_]), R_us[f'errors of {n_} months|pr{n_} - {o_}'])
    row_us(f'{set_}, all past errors minus recal', yy(A_us, D_), R_us['all past errors|pr - recal'])
    # the safety-first rule
    for v_, key, lab_ in (('base', 'rule SF', 'base'), ('common fallback', 'rule SF, common fallback', 'common fallback')):
        S_us = {w: only_us(ur_[('ens', 'SF', v_, '', w)], crops) for w in ('median', 'mean', 'pr', 'pr36', 'raw', 'recal')}; bl_ = {w: {k: 100.0 * (v[0] < v[2] - 1e-12) for k, v in z.items()} for w, z in S_us.items()}
        for lab in PAIR_: wa, wb = lab.split(' - '); row_us(f'{set_}, {key}, {lab}', yy(S_us[wa], S_us[wb]), R_us[f'{key}|{lab}'])
        for wa, wb in (('median', 'recal'), ('median', 'pr36'), ('recal', 'pr36')): row_us(f'{set_}, sales below, {lab_}, {wa} - {wb}', yearly_us({k: bl_[wa][k] - bl_[wb][k] for k in bl_[wa]}, crops), R_us[f'rule SF, sales below reference, {lab_}|{wa} - {wb}'])
        row_us(f"{set_}, {'U3' if v_ == 'base' else 'U4'}", yearly_us({k: bl_['median'][k] - bl_['recal'][k] for k in bl_['median']}, crops), J_['secondary']['S3' if v_ == 'base' else 'S4'])
        for w, z in S_us.items():
            t = J_['table4'][f'SF|{v_}|{w}']; low_ = [100 * (v[2] - v[0]) for v in z.values() if v[0] < v[2] - 1e-12]
            for q_, v in (('n', len(z)), ('below_reference', len(low_)), ('fallback_used', sum(x[3] for x in z.values())), ('same', sum(z[k][1] == S_us['median'][k][1] for k in z)), ('earlier', sum(z[k][1] < S_us['median'][k][1] for k in z)), ('later', sum(z[k][1] > S_us['median'][k][1] for k in z))): chk(f'v1.26 U.S., {set_}, safety first, {v_}, {w}: {q_}', v, t[q_], tol=0.5)
            for q_, v in (('below_reference_pct', mv(yearly_us(bl_[w], crops))), ('depth_when_below_pct', mv(low_)), ('mean_value_pct', mv(yearly_us({k: 100 * x[0] for k, x in z.items()}, crops)) - 100)): chk(f'v1.26 U.S., {set_}, safety first, {v_}, {w}: {q_}', v, t[q_], tol=1e-4)
            if set_ == 'all crops' and w != 'mean':
                e_ = UX_['shortfall'][v_]; sh_ = {k: 100 * max(x[2] - x[0], 0) for k, x in z.items()}; chk(f'v1.26 U.S., {v_}, {w}: average shortfall', mv(yearly_us(sh_)), e_['ways'][w]['average'], tol=1e-4); chk(f'v1.26 U.S., {v_}, {w}: no safe option, percent', mv(yearly_us({k: 100.0 * x[3] for k, x in z.items()})), e_['ways'][w]['fallback_pct'], tol=1e-4)
        if set_ == 'all crops':
            sh2 = {w: {k: 100 * max(x[2] - x[0], 0) for k, x in z.items()} for w, z in S_us.items()}
            for lab in PAIR_:
                wa, wb = lab.split(' - '); x = [0.0 if abs(v) < 1e-9 else v for v in yearly_us({k: sh2[wa][k] - sh2[wb][k] for k in sh2[wa]})]; t = UX_['shortfall'][v_][lab]; chk(f'v1.26 U.S., average shortfall, {v_}, {lab}', mv(x), t['mean'], tol=1e-4); chk(f'v1.26 U.S., average shortfall, {v_}, {lab}: years above zero', sum(z > 0 for z in x), t['positive'], tol=0.5); chk(f'v1.26 U.S., average shortfall, {v_}, {lab}: years below zero', sum(z < 0 for z in x), t['negative'], tol=0.5)
    for w in ('median', 'mean', 'pr', 'pr36', 'raw', 'recal'):
        z = only_us(main_us(w), crops); t = J_['table4'][f'B|base|{w}']; chk(f'v1.26 U.S., {set_}, monthly rule, {w}: value', mv(yearly_us({k: 100 * x[0] for k, x in z.items()}, crops)) - 100, t['mean_value_pct'], tol=1e-4)
        for q_, f_ in (('same', lambda a, b: a == b), ('earlier', lambda a, b: a < b), ('later', lambda a, b: a > b)): chk(f'v1.26 U.S., {set_}, monthly rule, {w}: {q_}', sum(f_(z[k][1], M_[k][1]) for k in z), t[q_], tol=0.5)
A_ = US_['all crops']; mE_, mD_, mM_ = [main_us(w) for w in ('pr36', 'recal', 'median')]
for u_, t in A_['by_state_mean_pp'].items():
    for lab, (a, b) in (('pr36_minus_recal', (mE_, mD_)), ('recal_minus_median', (mD_, mM_))): chk(f'v1.26 U.S., {u_}: {lab}', mv([100 * (a[k][0] - b[k][0]) for k in a if k[1] == u_]), t[lab], tol=1e-4)
for m_, T_ in A_['single_models'].items():
    for lab, t in T_.items(): wa, wb = lab.split(' - '); row_us(f'{m_} alone, {lab}', yearly_us(diff_us(main_us(wa, m_), main_us(wb, m_))), t)
chk('v1.26 U.S.: one number per waiting time, same month', sum(main_us('mark36')[k][1] == mE_[k][1] for k in mE_), A_['one_number_markdown']['same_month_as_pr36'], tol=0.5); chk('v1.26 U.S.: one number, the second program', UC_['one_number_same_month'], A_['one_number_markdown']['same_month_as_pr36'], tol=0.5)
# the second program against the registered one: intervals (other draws), scores, fixed selling month, screen
for q_, t in (('sign_flip', 'ci90'), ('studentized_bootstrap', 'boot_t90'), ('combined', 'wide90')):
    for i_ in (0, 1): chk(f'v1.26 U.S., second program: {q_}, end {i_}', UC_[q_][i_], A_['primary'][t][i_], tol=0.01)
for k_ in ('S1', 'S2', 'S3', 'S4'):
    for q_, t in (('sign_flip', 'ci90'), ('studentized_bootstrap', 'boot_t90')):
        for i_ in (0, 1): chk(f'v1.26 U.S., second program: {k_}, {q_}, end {i_}', UC_['secondary'][k_][q_][i_], A_['secondary'][k_][t][i_], tol=0.05)
for w in ('raw', 'recal', 'pr', 'pr36'):
    for q_ in ('qs', 'cov80', 'width80'): chk(f'v1.26 U.S., second program: {q_} of {w}', UC_['scores'][w][q_], A_['scores'][w][q_], tol=1e-3)
for w in ('median', 'recal', 'pr36'): chk(f'v1.26 U.S., second program: {w} against the fixed selling month', UC_['calendar'][w], A_['calendar'][f'{w} - calendar']['mean'], tol=1e-4)
for q_ in ('decision_months', 'flagged', 'switches', 'switches_caught', 'flagged_on_path', 'months_on_path', 'n', 'same_month_as_recal'): chk(f'v1.26 U.S., second program: screen, {q_}', UC_['screen'][q_], A_['screening'][q_], tol=0.5)
chk('v1.26 U.S., second program: sales that differ', UC_['different'], 0, tol=0.5); chk('v1.26 U.S., second program: case', UC_['case'], int(A_['primary']['verdict'][5]), tol=0.5)
ens_ = json.load(open(UF_ + 'results/check_us_from_ensemble.json')); chk('v1.26 U.S., second program from the stored ensemble: sales that differ', ens_['different'], 0, tol=0.5); chk('v1.26 U.S., second program from the stored ensemble: mean', ens_['mean'], UC_['mean'], tol=1e-9)
# descriptive additions
G_ = UX_['agreement']; K3 = [(mM_[k][1], mD_[k][1], mE_[k][1]) for k in mM_]
for q_, v in (('state_seasons', len(K3)), ('all_three_same', sum(a == b == c for a, b, c in K3)), ('distribution_as_median', sum(a == b for a, b, _ in K3)), ('recent_errors_as_median', sum(a == c for a, _, c in K3)), ('recent_errors_as_distribution', sum(b == c for _, b, c in K3))): chk(f'v1.26 U.S., agreement: {q_}', v, G_[q_], tol=0.5)
for lab, (a, b) in (('pr36 - recal', (mE_, mD_)), ('recal - median', (mD_, mM_))):
    x = [100 * (a[k][0] - b[k][0]) for k in a if a[k][1] != b[k][1]]; t = G_[lab]; up_, dn_ = [v for v in x if v > 1e-9], [v for v in x if v < -1e-9]
    for q_, v in (('different', len(x)), ('first_better', len(up_)), ('first_worse', len(dn_)), ('first_earlier', sum(a[k][1] < b[k][1] for k in a)), ('first_later', sum(a[k][1] > b[k][1] for k in a))): chk(f'v1.26 U.S., {lab}: {q_}', v, t[q_], tol=0.5)
    for q_, v in (('mean_absolute', mv([abs(v) for v in x])), ('mean_gain_when_better', mv(up_)), ('mean_loss_when_worse', mv(dn_))): chk(f'v1.26 U.S., {lab}: {q_}', v, t[q_], tol=1e-4)
x = yearly_us({k: 100 * (v[0] - 1) for k, v in mM_.items()}); chk('v1.26 U.S.: the median over a sale at harvest', mv(x), UX_['forecasts']['median over a harvest sale']['mean'], tol=1e-4)
# the downloads: coverage and gaps of every state, state-seasons with a missing sale month, the best month in hindsight
MON_ = {m: i for i, m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}; ITEM_ = {'wheat': 'WHEAT, WINTER - PRICE RECEIVED, MEASURED IN $ / BU', 'corn': 'CORN, GRAIN - PRICE RECEIVED, MEASURED IN $ / BU', 'soybeans': 'SOYBEANS - PRICE RECEIVED, MEASURED IN $ / BU'}; pr_ = {}
for c_ in CR_:
    for r in csv_.DictReader(open(UF_ + f'data/nass_prices_received_{c_}.csv', newline='')):
        if r['Data Item'] == ITEM_[c_] and r['Geo Level'] == 'STATE' and r['Program'] == 'SURVEY' and r['Period'] in MON_:
            try: pr_[(c_, r['State'], 12 * int(r['Year']) + MON_[r['Period']])] = float(r['Value'].replace(',', ''))
            except ValueError: pass
T0_, T1_ = 12 * 1977, 12 * 2026 + 7; ff_ = {int(a[:4]) * 12 + int(a[5:7]) - 1: float(b) for a, b in list(csv_.reader(open(UF_ + 'data/fedfunds.csv')))[1:]}; used_ = {}; miss_ = 0; best_ = {}
for key, t in N['us_panel_info'].items():
    c_, st__ = key.split('|'); have = [(c_, st__, m_) in pr_ for m_ in range(T0_, T1_ + 1)]; gap_ = max((len(z) for z in ''.join('x' if h_ else '.' for h_ in have).split('x')), default=0)
    chk(f'v1.26 U.S., {key}: share of months', sum(have) / len(have), t['coverage'], tol=6e-5); chk(f'v1.26 U.S., {key}: longest gap', gap_, t['longest_gap'], tol=0.5); chk(f'v1.26 U.S., {key}: used', sum(have) >= 0.95 * len(have) and gap_ <= 3, t['used'], tol=0.5)
    if t['used']:
        for s_ in YR_:
            m0_ = 12 * s_ + t['harvest_end_month'] - 1; ps_ = [pr_.get((c_, st__, m0_ + k)) for k in range(9)]
            if None in ps_: miss_ += 1; continue
            rr_ = ff_[m0_] / 100 + 0.05; best_[(c_, st__, s_)] = 100 * (max((p_ / ps_[0] * 0.997 ** k - 0.003 * k) / (1 + rr_) ** (k / 12) for k, p_ in enumerate(ps_)) - 1)
chk('v1.26 U.S.: state-seasons with a missing sale month', miss_, len(A_['left_out']), tol=0.5); chk('v1.26 U.S.: state-seasons with all prices', len(best_), A_['state_seasons'], tol=0.5); chk('v1.26 U.S.: the best month in hindsight', mv(yearly_us(best_)), UX_['forecasts']['best month in hindsight over a harvest sale'], tol=1e-4)

# ---- v1.27: checks after the outside audit of v1.25 (docs/analysis_spec_v1.27.md)
# (a) the month at the edge of the window, with the second program: o' > o - (W + 1) instead of o' > o - W
WE = N['window_edge']; spread27 = SCM.spread; memo27 = {}; sale27 = {('recal', c): SCM.monthly_rule('recal', *c) for c in cells} | {('median', c): SCM.monthly_rule('median', *c) for c in cells}
def window27(w_):
    def f(o, h, window):
        if (o, h, w_) not in memo27: memo27[(o, h, w_)] = spread27(o, h, w_)
        return memo27[(o, h, w_)]
    return f
for w_ in (24, 36, 48, 60):
    got = {}
    for lab, e_ in (('window of the paper', 0), ('with the month at the edge', 1)):
        SCM.spread = window27(w_ + e_); got[e_] = {c: SCM.monthly_rule('pr36', *c) for c in cells}; t = WE[str(w_)][lab]
        for o_, name in (('recal', 'minus the distribution'), ('median', 'minus the median')):
            y = [mv([100 * (got[e_][c][1] - sale27[(o_, c)][1]) for c in cells if c[1] == s_]) for s_ in S]; iv = SCM.interval(y)
            chk(f'v1.27 {w_} months, {lab}, {name}', mv(y), t[name]['mean'], tol=1e-4); chk(f'v1.27 {w_} months, {lab}, {name}: without 2025', mv(y[:-1]), t[name]['without_2025'], tol=1e-4)
            for i_ in (0, 1): chk(f'v1.27 {w_} months, {lab}, {name}: end {i_}', iv[i_], t[name]['ci90'][i_], tol=2e-3)
        chk(f'v1.27 {w_} months, {lab}: same month as the distribution', sum(got[e_][c][0] == sale27[('recal', c)][0] for c in cells), t['same month as the distribution'], tol=0.5)
        for q_, sh_ in (('below cost, own fallback', False), ('below cost, shared fallback', True)):
            z = [SCM.safety_rule('pr36', *c, sh_) for c in cells]; chk(f'v1.27 {w_} months, {lab}: {q_}', sum(v < b_ - 1e-12 for _, v, b_ in z), t[q_], tol=0.5)
    ch_ = {c: 100 * (got[1][c][1] - got[0][c][1]) for c in cells if got[1][c][0] != got[0][c][0]}; t = {(x['market'], x['season']): x['difference'] for x in WE[str(w_)]['sales in another month']}
    chk(f'v1.27 {w_} months: sales in another month', len(ch_), len(t), tol=0.5)
    for c, v in ch_.items(): chk(f'v1.27 {w_} months, {c[0]} {c[1]}', v, t.get(c), tol=1e-4)
SCM.spread = spread27
# (b) power for both readings of H1, with other random draws; the cap from the binomial distribution
def power27(d, shift, reps=6000):
    g_ = SCM.np.random.default_rng(99); d = SCM.np.array(d); x = (d - d.mean())[g_.integers(0, 13, (reps, 13))] + shift; pat = SCM.np.array(list(itertools.product([1.0, -1.0], repeat=13)))
    return float(SCM.np.mean([((x[i:i + 200] @ pat.T) >= x[i:i + 200].sum(axis=1)[:, None] - 1e-9).mean(axis=1) <= 0.05 for i in range(0, reps, 200)]))
hc_ = [sce('ens+R', 'prob', s_) - sce('ens+R', 'point', s_) for s_ in S]; hv_ = [100 * (mv(acc[('ens+R', 'prob', s_)]) - mv(acc[('ens+R', 'point', s_)])) for s_ in S]
for d, key in ((hc_, 'H1: ens+R prob - point'), (hv_, 'H1: ens+R prob - point, mean value')):
    t = N['power'][key]; chk(f'v1.27 {key}: mean', mv(d), t['observed_mean_pp'], tol=1e-4); chk(f'v1.27 {key}: power at the stated effect', power27(d, t['mde80_signflip_pp']), 0.80, tol=0.025)
    chk(f'v1.27 {key}: power 0.3 points below it', power27(d, t['mde80_signflip_pp'] - 0.3) < 0.80, True, tol=0.5); chk(f'v1.27 {key}: cap', sum(math.comb(13, i_) * (5 / 13) ** i_ * (8 / 13) ** (13 - i_) for i_ in range(5, 14)), t['power_cap'], tol=1e-9)
# (c) advice across the trainings of the networks, and close calls
AS_ = N['advice_stability']; run5 = [f'paper_seed{i_}' for i_ in range(1, 6)]; run15 = [f'{v_}_seed{i_}' for v_ in ('paper', 'no_average', 'larger') for i_ in range(1, 6)]
def closest27(way, m, s_):
    may = SCM.month(f'{s_}-05'); r = SCM.policy[may] + 0.05; p0 = SCM.price[(m, may)]; g_ = []
    for k in range(8):
        now = SCM.price[(m, may + k)] / p0; v = float(SCM.net(now, k, r)); best = max(1 / float((1 / SCM.net(now * SCM.ratios(way, m, may + k, j - k), j, r).clip(min=1e-6)).mean()) for j in range(k + 1, 9))
        g_.append(abs(100 * (best / v - 1)))
        if v >= best: break
    return min(g_)
for w in ('median', 'recal', 'pr36'):
    near = {c: closest27(w, *c) for c in cells}
    for g_, rr in (('five', run5), ('fifteen', run15)):
        mon = {c: len({drs[(r_, w, *c)][0] for r_ in rr}) for c in cells}; dif = {c: mv([100 * abs(drs[(a, w, *c)][1] - drs[(b_, w, *c)][1]) for a, b_ in itertools.combinations(rr, 2)]) for c in cells}
        rg_ = {c: 100 * (max(drs[(r_, w, *c)][1] for r_ in rr) - min(drs[(r_, w, *c)][1] for r_ in rr)) for c in cells}; ch_ = [c for c in cells if mon[c] > 1]; t = AS_['change'][w][g_]
        for q_, v in (('market_seasons', len(ch_)), ('most_months', max(mon.values())), ('difference_when_changing', mv([dif[c] for c in ch_])), ('difference_all', mv(list(dif.values()))), ('range_when_changing', mv([rg_[c] for c in ch_])), ('largest_range', max(rg_.values()))): chk(f'v1.27 {w}, {g_} runs: {q_}', v, t[q_], tol=1e-4)
        for x_ in (0.5, 1.0, 2.0):
            t = AS_['close calls'][w][f'{x_:g} percent']; chk(f'v1.27 {w}, {x_:g} percent: close calls', sum(v < x_ for v in near.values()), t['close'], tol=0.5)
            chk(f'v1.27 {w}, {g_} runs, {x_:g} percent: changing if close', sum(near[c] < x_ for c in ch_), t[g_]['changing_if_close'], tol=0.5); chk(f'v1.27 {w}, {g_} runs, {x_:g} percent: changing if not', sum(near[c] >= x_ for c in ch_), t[g_]['changing_if_not'], tol=0.5)
for lab, t in AS_['two ways in the run of the paper'].items():
    wa, wb = lab.split(' - '); x = [100 * (drs[('stored', wa, *c)][1] - drs[('stored', wb, *c)][1]) for c in cells if drs[('stored', wa, *c)][0] != drs[('stored', wb, *c)][0]]
    for q_, v in (('different', len(x)), ('better', sum(v > 0 for v in x)), ('worse', sum(v < 0 for v in x)), ('mean_absolute', mv([abs(v) for v in x]))): chk(f'v1.27 {lab}: {q_}', v, t[q_], tol=1e-4)
chk('v1.27 runs in which distribution and median differ before 2020', sum(any(drs[(r_, 'recal', *c)][0] != drs[(r_, 'median', *c)][0] for c in cells if c[1] < 2020) for r_ in run15), AS_['runs in which distribution and median differ before 2020'], tol=0.5)
# (d) forecast levels at or below zero in the stored forecasts
n_, low_ = 0, []
for f27 in ('local_forecasts.csv.gz', 'colab_forecasts.csv.gz'):
    with gzip.open(B + f27, 'rt', newline='') as f_:
        g_ = csv.reader(f_); hd = next(g_); i0 = hd.index('q0.05')
        for r in g_:
            n_ += 1
            if min(map(float, r[i0:i0 + 19])) <= 0: low_.append((r[hd.index('model')], r[hd.index('unique_id')], r[hd.index('origin')], int(r[hd.index('h')])))
t = N['forecast_audit']['levels at or below zero']; chk('v1.27 stored forecasts', n_, t['forecasts'], tol=0.5); chk('v1.27 forecasts with a level at or below zero', len(low_), len(t['affected']), tol=0.5)
chk('v1.27 the same forecasts', sorted(low_) == sorted((x['model'], x['series'], x['origin'], x['lead']) for x in t['affected']), True, tol=0.5)
# (e) the U.S. sales with the month at the edge: means and counts from the stored sales, the rest from the second program
UE_ = N['us_edge']; ue_ = {}
with gzip_.open(UF_ + 'results/us_edge_rows.csv.gz', 'rt', newline='') as f_:
    for r in csv_.DictReader(f_): ue_.setdefault(r['rule'] if r['rule'] == 'B' else r['variant'], {})[(r['crop'], r['unique_id'], int(r['season']))] = (float(r['V']), int(float(r['k'])), float(r['b']) if r['b'] else None)
Eb = ue_['B']; t36 = UE_['main comparison']['36']
def edge_us(lab, x, t):
    x = [0.0 if abs(v) < 1e-9 else v for v in x]; chk(f'v1.27 U.S., {lab}', mv(x), t['mean'], tol=1e-4); chk(f'v1.27 U.S., {lab}: median', st_.median(x), t['median'], tol=1e-4)
    for q_, v in (('positive', sum(z > 0 for z in x)), ('negative', sum(z < 0 for z in x)), ('zero', sum(z == 0 for z in x))): chk(f'v1.27 U.S., {lab}: years {q_}', v, t[q_], tol=0.5)
edge_us('with the edge, recent errors minus distribution', yearly_us(diff_us(Eb, mD_)), t36['with the month at the edge']); edge_us('with the edge, recent errors minus median', yearly_us(diff_us(Eb, mM_)), t36['with the month at the edge, minus the median'])
edge_us('with the edge, recent errors minus all past errors', yearly_us(diff_us(Eb, main_us('pr'))), UE_['U2 with 36 months']['with the month at the edge'])
for c_ in CR_: edge_us(f'with the edge, {c_}', yearly_us(diff_us(only_us(Eb, (c_,)), only_us(mD_, (c_,))), (c_,)), UE_['crops']['with the month at the edge'][c_])
x = [100 * (Eb[k][0] - mE_[k][0]) for k in Eb if Eb[k][1] != mE_[k][1]]; t = UE_['sales in another month']['36']
for q_, v in (('state_seasons', len(x)), ('of', len(Eb)), ('better', sum(v > 1e-9 for v in x)), ('worse', sum(v < -1e-9 for v in x)), ('mean_absolute', mv([abs(v) for v in x]))): chk(f'v1.27 U.S., sales in another month: {q_}', v, t[q_], tol=1e-4)
for v_ in ('base', 'common fallback'):
    be_ = {k: 100.0 * (z[0] < z[2] - 1e-12) for k, z in ue_[v_].items()}; bm_ = {k: 100.0 * (z[0] < z[2] - 1e-12) for k, z in ur_[('ens', 'SF', v_, '', 'median')].items()}; t = UE_['sales below the reference price']['with the month at the edge'][v_]
    chk(f'v1.27 U.S., {v_}: share below the reference price', mv(yearly_us(be_)), t['share_pct'], tol=1e-4); edge_us(f'{v_}: median minus recent errors', yearly_us({k: bm_[k] - be_[k] for k in be_}), t)
ed_ = UC_['edge']; chk('v1.27 U.S., second program: sales that differ', ed_['different'], 0, tol=0.5); chk('v1.27 U.S., second program: case', ed_['case'], t36['with the month at the edge']['case'], tol=0.5)
for i_ in (0, 1): chk(f'v1.27 U.S., second program: combined interval, end {i_}', ed_['combined'][i_], t36['with the month at the edge']['wide90'][i_], tol=0.01)
for w_ in (24, 48, 60): chk(f'v1.27 U.S., second program: mean with {w_} months', ed_[f'mean with {w_} months'], UE_['main comparison'][str(w_)]['with the month at the edge']['mean'], tol=1e-4)
for w_ in (24, 36, 48, 60): t = UE_['main comparison'][str(w_)]['window of the program']; z = US_['all crops']['primary'] if w_ == 36 else US_['all crops']['robustness'][f'errors of {w_} months|pr{w_} - recal']; chk(f'v1.27 U.S., {w_} months: the registered difference', t['mean'], z['mean'], tol=1e-5)
# (f) the contribution of every changed sale to H1 and to the lead of the recent errors (values from the second program)
nm_ = {s_: sum(c[1] == s_ for c in cells) for s_ in S}; q_all = N['three_way_cases']
for q in q_all:
    v = {w: 100 * drs[('stored', w, q['market'], q['season'])][1] for w in ('median', 'recal', 'pr36')}; lab = f"{q['market']} {q['season']}"
    chk(f'v1.27 {lab}: contribution to distribution minus median', (v['recal'] - v['median']) / nm_[q['season']] / 13, q['contribution_d_minus_m'], tol=1e-5)
    chk(f'v1.27 {lab}: contribution to recent errors minus distribution', (v['pr36'] - v['recal']) / nm_[q['season']] / 13, q['contribution_r_minus_d'], tol=1e-5)
chk('v1.27 the contributions add up to H1', sum(q['contribution_d_minus_m'] for q in q_all), mv(hv_), tol=1e-4); chk('v1.27 sales behind H1', sum(q['contribution_d_minus_m'] != 0 for q in q_all), 8, tol=0.5)

# ---- v1.28: after the review of v1.27 and the roadmap (docs/analysis_spec_v1.28.md)
# (a) the first close call against the month in which the five trainings part; the paths come from the second program
def path28(P, way, m, s_):
    # relative gain (percent) of the best later month over selling now, month by month until the sale
    may = P.month(f'{s_}-05'); r = P.policy[may] + 0.05; p0 = P.price[(m, may)]; g_ = []
    for k in range(8):
        now = P.price[(m, may + k)] / p0; v = float(P.net(now, k, r)); best = max(1 / float((1 / P.net(now * P.ratios(way, m, may + k, j - k), j, r).clip(min=1e-6)).mean()) for j in range(k + 1, 9))
        g_.append(100 * (best / v - 1))
        if v >= best: break
    return g_
def when28(first, parts): return 'never' if first is None else 'before' if first < parts else 'same month' if first == parts else 'after'
W3 = ('median', 'recal', 'pr36'); path0 = {(w, c): path28(SCM, w, *c) for w in W3 for c in cells}; first28 = lambda g_: next((i_ for i_, x in enumerate(g_) if abs(x) < 1), None)
def table28(source, others):
    # source: {(way, case): path of the run that gives the warning}; others: the runs whose sale months are compared
    out = []
    for w in W3:
        for c in cells:
            ks_ = [drs[(r_, w, *c)][0] for r_ in others]; vs_ = [100 * drs[(r_, w, *c)][1] for r_ in others]; pr_ = list(itertools.combinations(range(len(others)), 2))
            out.append((w, c, len(set(ks_)) > 1, when28(first28(source[(w, c)]), min(ks_)), mv([abs(vs_[a] - vs_[b_]) for a, b_ in pr_]), sum(ks_[a] != ks_[b_] for a, b_ in pr_), sum(abs(ks_[a] - ks_[b_]) for a, b_ in pr_), mv(ks_)))
    return out
even28 = lambda f_: mv([mv([v for c, v in f_.items() if c[1] == s_]) for s_ in S]); T28 = table28(path0, run5); TM_ = AS_['timing of the first close call']; LB_ = ('before', 'same month', 'after', 'never')
for lb in LB_:
    chk(f'v1.28 first close call {lb}: all cases', sum(x[2] and x[3] == lb for x in T28), TM_['all'][lb], tol=0.5)
    for w in W3: chk(f'v1.28 first close call {lb}: {w}', sum(x[2] and x[3] == lb and x[0] == w for x in T28), TM_[w][lb], tol=0.5)
for q_, v in (('cases', sum(x[2] for x in T28)), ('market-seasons behind the cases', len({x[1] for x in T28 if x[2]})), ('close calls', sum(x[3] != 'never' for x in T28)), ('close calls that did not change', sum(x[3] != 'never' and not x[2] for x in T28)), ('market-seasons with a close call', len({x[1] for x in T28 if x[3] != 'never'}))): chk(f'v1.28 {q_}', v, TM_[q_], tol=0.5)
may28 = {k: abs(g_[0]) < 1 for k, g_ in path0.items()}; chk('v1.28 close calls in May', sum(may28.values()), TM_['May alone']['close calls'], tol=0.5); chk('v1.28 close calls in May: changing', sum(may28[(x[0], x[1])] and x[2] for x in T28), TM_['May alone']['changing'], tol=0.5)
# (b) the weight of the changes, for the three settings, and over pairs of trainings
for set_, lab in (('paper', 'paper'), ('larger', 'larger'), ('no_average', 'no_average')):
    X_ = table28(path0, [f'{set_}_seed{i_}' for i_ in range(1, 6)]); by_ = {w: {x[1]: x[4] for x in X_ if x[0] == w} for w in W3}; t = AS_['weight of the changes'][lab]; ys_ = {w: [mv([v for c, v in by_[w].items() if c[1] == s_]) for s_ in S] for w in W3}
    for w in W3:
        for q_, v in (('market_seasons_equal', mv(list(by_[w].values()))), ('harvests_equal', mv(ys_[w])), ('without_2025', mv(ys_[w][:-1]))): chk(f'v1.28 {lab}, {w}: difference between two trainings, {q_}', v, t[w][q_], tol=1e-4)
    chk(f'v1.28 {lab}: harvests without which the distribution is not the steadiest', [s_ for i_, s_ in enumerate(S) if min(sum(ys_[w]) - ys_[w][i_] for w in ('median', 'pr36')) <= sum(ys_['recal']) - ys_['recal'][i_]] == t['harvests without which the distribution is not the steadiest'], True, tol=0.5)
for w in W3:
    x = [z for z in T28 if z[0] == w]; p_ = even28({z[1]: z[5] / 10 for z in x}); t = AS_['pairs of trainings'][w]
    for q_, v in (('pairs in different months', sum(z[5] for z in x)), ('share_pct', 100 * p_), ('months apart when different', even28({z[1]: z[6] / 10 for z in x}) / p_), ('points apart when different', even28({z[1]: z[4] for z in x}) / p_), ('points apart, all pairs', even28({z[1]: z[4] for z in x})), ('months stored', even28({z[1]: z[7] for z in x}))): chk(f'v1.28 pairs of trainings, {w}: {q_}', v, t[q_], tol=1e-4)
    chk(f'v1.28 sales that one training moves, {w}', max(sum(drs[(r_, w, *c)][0] != drs[('stored', w, *c)][0] for c in cells) for r_ in run5), max(AS_['sales that one training moves against the run of the paper'][w]), tol=0.5)
# (c) the share of the differences that a warning covers; the warning from the paper's run and from each training in turn (their paths from the second program)
def cover28(X_):
    z = {lb: sum(even28({x[1]: x[4] * (x[2] and x[3] == lb) for x in X_ if x[0] == w}) for w in W3) for lb in LB_}; tot = sum(z.values()); return {lb: 100 * v / tot for lb, v in z.items()}
for lb, v in cover28(T28).items(): chk(f'v1.28 share of the differences, first close call {lb}', v, AS_['share of the differences']['warning from the run of the paper'][lb], tol=1e-3)
for r_ in run5:
    mem = {k: dict(v) for k, v in SCM.members.items()}
    for k, m_, q in SN.read(B + f'deep_refits/{r_}.csv.xz'):
        if k in mem and m_ in mem[k]: mem[k][m_] = q
    P_ = SN.program_with(mem); src28 = {(w, c): path28(P_, w, *c) for w in W3 for c in cells}; chk(f'v1.28 {r_}: sale months of the second program', sum((len(g_) - 1 if g_[-1] <= 0 else 8) != drs[(r_, w, *c)][0] for (w, c), g_ in src28.items()), 0, tol=0.5)
    for lb, v in cover28(table28(src28, [x for x in run5 if x != r_])).items(): chk(f'v1.28 share of the differences, warning from {r_}, {lb}', v, AS_['share of the differences']['warning from one training for the other four'][r_][lb], tol=1e-3)
# (d) where the differences go, in Pakistan: values from the second program (eleven and seven models)
GN_ = N['gross_net']; ROWS_ = {}
for r in csv.DictReader(open(B + 'gross_net_rows.csv')): ROWS_.setdefault(r['comparison'], {})[(r['market'], int(r['season']))] = float(r['difference'])
def parts28(d, moved, groups):
    # d: {case: difference}; groups: functions that give the key of every step of averaging, from the case to the harvest
    lev, g_ = d, []
    mean_abs = lambda f_, rest: abs(f_['all']) if set(f_) == {'all'} else None
    def up(f_, key):
        o_ = {}
        for k, v in f_.items(): o_.setdefault(key(k), []).append(v)
        return {k: mv(v) for k, v in o_.items()}
    def full(f_, fs):
        for key in fs: f_ = up(f_, key)
        return f_['all']
    st = [full({k: abs(v) for k, v in d.items()}, groups)]; cur = d
    for i_, key in enumerate(groups): cur = up(cur, key); st.append(full({k: abs(v) for k, v in cur.items()}, groups[i_ + 1:]))
    return st, 100 * full({k: float(k in moved) for k in d}, groups), full({k: max(v, 0) for k, v in d.items()}, groups), full({k: min(v, 0) for k, v in d.items()}, groups), full(d, groups)
def block28(x, b_, seed=5):
    g_ = SCM.np.random.default_rng(seed); n = len(x); k = -(-n // b_); a = g_.integers(0, n, (60000, k)); m_ = SCM.np.zeros(60000); xx = SCM.np.array(x)
    for i_ in range(n): m_ += xx[(a[:, i_ // b_] + i_ % b_) % n]
    return SCM.np.quantile(m_ / n, [0.05, 0.95])
GP_ = [lambda c: c[1], lambda s_: 'all']
for set_, KS_ in (('eleven', K11), ('seven', K7)):
    for lab, a_, b_ in (('D - M', 'recal', 'median'), ('R - D', 'pr36', 'recal')):
        key28 = f'{lab}, {set_}'; d = {c: 100 * (KS_[a_][c][1] - KS_[b_][c][1]) for c in cells}; d = {c: v if abs(v) > 1e-6 else 0.0 for c, v in d.items()}; mvd = {c for c in cells if KS_[a_][c][0] != KS_[b_][c][0]}; st, q, up_, dn_, net_ = parts28(d, mvd, GP_); t = GN_['comparisons'][key28]
        chk(f'v1.28 {key28}: stored rows agree', max(abs(ROWS_[key28][c] - d[c]) for c in cells) < 1e-4, True, tol=0.5)
        for q_, v in (('changed', len(mvd)), ('weighted_share_changed_pct', q), ('gross', st[0]), ('gross_when_changed', st[0] / (q / 100)), ('plain_mean_when_changed', mv([abs(d[c]) for c in mvd])), ('gains', up_), ('losses', dn_), ('net', net_), ('better', sum(v > 0 for v in d.values())), ('worse', sum(v < 0 for v in d.values()))): chk(f'v1.28 {key28}: {q_}', v, t[q_], tol=1e-4)
        for q_, v in (('unique_id', 100 * (st[0] - st[1]) / st[0]), ('season', 100 * (st[1] - st[2]) / st[0]), ('net', 100 * st[2] / st[0])): chk(f'v1.28 {key28}: percent, {q_}', v, t['share_pct'][q_], tol=1e-3)
        less = []
        for s_ in S:
            e_ = {c: v for c, v in d.items() if c[1] != s_}; z = parts28(e_, mvd, GP_)[0]; less.append(100 * (1 - z[2] / z[0])); chk(f'v1.28 {key28} without {s_}: percent that cancels', less[-1], t['one harvest left out'][str(s_)]['cancels_pct'], tol=1e-3)
        y = [mv([d[c] for c in cells if c[1] == s_]) for s_ in S]; one_ = [(sum(y) - v) / 12 for v in y]; two_ = [(sum(y) - y[i_] - y[j_]) / 11 for i_ in range(13) for j_ in range(i_)]; t2 = GN_['influence'][key28]
        for q_, v in (('one', one_), ('two', two_)): chk(f'v1.28 {key28}: {q_} left out, smallest', min(v), t2[q_]['min'], tol=1e-4); chk(f'v1.28 {key28}: {q_} left out, largest', max(v), t2[q_]['max'], tol=1e-4); chk(f'v1.28 {key28}: {q_} left out, positive', sum(z > 1e-6 for z in v), t2[q_]['n_positive'], tol=0.5)
        iv = SCM.interval(y); t2 = GN_['intervals'][key28]; two = sum(d.get((m_, 2025), 0) for m_ in ('Lahore', 'Multan')) / 5 / 13; g2 = sum(abs(d.get((m_, 2025), 0)) for m_ in ('Lahore', 'Multan')) / 5 / 13
        for i_ in (0, 1): chk(f'v1.28 {key28}: sign-flip interval, end {i_}', iv[i_], t2['sign flips'][i_], tol=2e-3)
        for b2 in (1, 2, 3, 4):
            e_ = block28(y, b2)
            for i_ in (0, 1): chk(f'v1.28 {key28}: blocks of {b2}, end {i_}, other draws', e_[i_], t2[f'blocks of {b2}'][i_], tol=0.08)
        chk(f'v1.28 {key28}: Lahore and Multan 2025, share of the net difference', 100 * two / net_, t['Lahore and Multan in 2025']['share_of_net_pct'], tol=1e-2); chk(f'v1.28 {key28}: Lahore and Multan 2025, share of the gross difference', 100 * g2 / st[0], t['Lahore and Multan in 2025']['share_of_gross_pct'], tol=1e-3)
# (e) the median of one ensemble with the risk around the median of the other, by the second program
CF_ = N['crossed_forecasts']; cr_ = {(r['median'], r['risk'], r['way'], r['market'], int(r['season'])): (int(r['month']), float(r['value'])) for r in csv.DictReader(open(B + 'crossed_forecasts_rows.csv'))}; two_p = {'eleven': SCM, 'seven': SC7}; far_ = 0
for c0, r0 in itertools.product(two_p, repeat=2):
    A_, R_ = two_p[c0], two_p[r0]; mid = lambda P, m_, o, h: float(P.ratios('median', m_, o, h)[0]); old_ = A_.ratios; new_ = {}
    for w in W3:
        A_.ratios = (lambda way, m_, o, h, w=w: old_('median', m_, o, h)) if w == 'median' else (lambda way, m_, o, h, w=w: (R_.ratios if R_ is not A_ else old_)(w, m_, o, h) * float(old_('median', m_, o, h)[0]) / float((R_.ratios if R_ is not A_ else old_)('median', m_, o, h)[0]))
        for c in cells: new_[(w, c)] = A_.monthly_rule(w, *c); far_ += new_[(w, c)][0] != cr_[(c0, r0, w, *c)][0] or abs(new_[(w, c)][1] - cr_[(c0, r0, w, *c)][1]) > 1e-6
    A_.ratios = old_
    for lab, a_, b_ in (('R - D', 'pr36', 'recal'), ('D - M', 'recal', 'median')):
        y = [mv([100 * (new_[(a_, c)][1] - new_[(b_, c)][1]) for c in cells if c[1] == s_]) for s_ in S]; t = CF_['combinations'][f'median of {c0}, risk of {r0}'][lab]
        for q_, v in (('mean', mv(y)), ('without 2025', mv(y[:-1])), ('2025', y[-1]), ('sales that differ', sum(new_[(a_, c)][0] != new_[(b_, c)][0] for c in cells))): chk(f'v1.28 median of {c0}, risk of {r0}, {lab}: {q_}', v, t[q_], tol=1e-4)
chk('v1.28 crossed forecasts: sales that differ between the two programs, of 720', far_, 0, tol=0.5)
# (f) the U.S. test: where the differences go, the burden, the weights and the same harvests; from the stored sales with plain Python
UG_, UB_, UW_ = N['us_gross_net'], N['us_burden'], N['us_years']; GO_ = {'states, crops, harvests': [lambda k: (k[0], k[2]), lambda k: k[1], lambda s_: 'all'], 'states, harvests, crops': [lambda k: (k[0], k[2]), lambda k: k[0], lambda c_: 'all']}
for lab, a, b_ in (('R - D', mE_, mD_), ('D - M', mD_, mM_)):
    d = {k: v if abs(v) > 1e-6 else 0.0 for k, v in diff_us(a, b_).items()}; mvd = {k for k in a if a[k][1] != b_[k][1]}
    for o_, g_ in GO_.items():
        st, q, up_, dn_, net_ = parts28(d, mvd, g_); t = UG_['comparisons'][lab][o_]; nm = ('unique_id', 'crop', 'season') if o_.endswith('harvests') else ('unique_id', 'season', 'crop')
        for q_, v in (('sales', len(d)), ('changed', len(mvd)), ('better', sum(v > 0 for v in d.values())), ('worse', sum(v < 0 for v in d.values())), ('weighted_share_changed_pct', q), ('gross', st[0]), ('gross_when_changed', st[0] / (q / 100)), ('plain_mean_when_changed', mv([abs(d[k]) for k in mvd])), ('gains', up_), ('losses', dn_), ('net', net_)): chk(f'v1.28 U.S., {lab}, {o_}: {q_}', v, t[q_], tol=1e-4)
        for i_, n_ in enumerate(nm): chk(f'v1.28 U.S., {lab}, {o_}: percent, {n_}', 100 * (st[i_] - st[i_ + 1]) / st[0], t['share_pct'][n_], tol=1e-3)
        chk(f'v1.28 U.S., {lab}, {o_}: percent left', 100 * st[3] / st[0], t['share_pct']['net'], tol=1e-3)
    for c_ in CR_:
        e_ = {k: v for k, v in d.items() if k[0] == c_}; st, q, *_, net_ = parts28(e_, mvd, [lambda k: k[2], lambda s_: 'all']); t = UG_['by crop'][lab][c_]; chk(f'v1.28 U.S., {lab}, {c_}: gross', st[0], t['gross'], tol=1e-4); chk(f'v1.28 U.S., {lab}, {c_}: net', net_, t['net'], tol=1e-4); chk(f'v1.28 U.S., {lab}, {c_}: changed', len(mvd & set(e_)), t['changed'], tol=0.5)
import importlib.util as il_
sp_ = il_.spec_from_file_location('check_us_', UF_ + 'check_us.py'); CU_ = il_.module_from_spec(sp_); sp_.loader.exec_module(CU_)                      # its intervals use other random signs and bisection
def described28(lab, x, t, key='ci90'):
    chk(f'v1.28 U.S., {lab}', mv(x), t['mean'], tol=1e-4); e_ = CU_.intervals(x)[0]
    for i_ in (0, 1): chk(f'v1.28 U.S., {lab}: end {i_}, other draws', e_[i_], t[key][i_], tol=0.03)
for var, lab in (('base', 'own fallback'), ('common fallback', 'shared fallback')):
    sf_ = {w: ur_[('ens', 'SF', var, '', w)] for w in W3}; lo_ = {w: {k: float(z[0] < z[2] - 1e-12) for k, z in f_.items()} for w, f_ in sf_.items()}; dp_ = {w: {k: 100 * max(z[2] - z[0], 0) for k, z in f_.items()} for w, f_ in sf_.items()}
    for n_, a in (('D - M', 'recal'), ('R - M', 'pr36')):
        t = UB_[lab][n_]; f28 = yearly_us({k: lo_[a][k] - lo_['median'][k] for k in lo_[a]}); z28 = yearly_us({k: dp_[a][k] - dp_['median'][k] for k in dp_[a]}); chk(f'v1.28 U.S., {lab}, {n_}: share below', 100 * mv(f28), t['share below, percentage points'], tol=1e-4); chk(f'v1.28 U.S., {lab}, {n_}: average distance', mv(z28), t['average distance, points'], tol=1e-4)
        chk(f'v1.28 U.S., {lab}, {n_}: equal at', -mv(z28) / mv(f28) if mv(z28) > 0 else -1, t['equal at'] if t['equal at'] is not None else -1, tol=1e-3)
        for b2 in (0, 5, 10, 15, 20): described28(f'{lab}, {n_}, burden {b2}', [u_ + b2 * v_ for u_, v_ in zip(z28, f28)], t['loss'][str(b2)])
d = diff_us(mE_, mD_); cy_ = {c_: yearly_us({k: v for k, v in d.items() if k[0] == c_}, (c_,)) for c_ in CR_}; all_ = yearly_us(d); rows28 = {r['harvest']: r for r in UW_['rows']}
for i_, s_ in enumerate(YR_):
    r = rows28[s_]; chk(f'v1.28 U.S. {s_}: main test', all_[i_], r['main'], tol=1e-5); chk(f'v1.28 U.S. {s_}: state-seasons', sum(k[2] == s_ for k in d), r['state_seasons'], tol=0.5)
    for c_ in CR_: chk(f'v1.28 U.S. {s_}: {c_}', cy_[c_][i_], r[f'main_{c_}'], tol=1e-5)
for n_, x in (('U1', yearly_us(diff_us(mD_, mM_))), ('U2', yearly_us(diff_us(mE_, main_us('pr')))), ('U3', None), ('U4', None)):
    if x is None: sf_ = {w: ur_[('ens', 'SF', 'base' if n_ == 'U3' else 'common fallback', '', w)] for w in ('median', 'recal')}; x = yearly_us({k: 100.0 * ((sf_['median'][k][0] < sf_['median'][k][2] - 1e-12) - (sf_['recal'][k][0] < sf_['recal'][k][2] - 1e-12)) for k in sf_['median']})
    chk(f'v1.28 U.S. yearly numbers of {n_}: largest difference', max(abs(v - rows28[s_][n_]) for v, s_ in zip(x, YR_)), 0, tol=1e-5)
described28('wheat a half', [0.5 * a + 0.25 * b_ + 0.25 * c_ for a, b_, c_ in zip(*(cy_[c_] for c_ in CR_))], UW_['weights']['wheat a half, corn and soybeans a quarter each']); described28('all state-seasons the same', [42 / 1768 * sum(v for k, v in d.items() if k[2] == s_) for s_ in YR_], UW_['weights']['every state-season the same']); chk('v1.28 U.S., plain mean of 1,768', mv(list(d.values())), UW_['weights']['every state-season the same']['mean'], tol=1e-5)
H13 = UW_['harvests 2013 to 2025']; chk('v1.28 U.S. wheat, 2013 to 2025', mv(cy_['wheat'][-13:]), H13['United States, wheat']['mean'], tol=1e-5); chk('v1.28 U.S. three crops, 2013 to 2025', mv(all_[-13:]), H13['United States, three crops']['mean'], tol=1e-5); chk('v1.28 Pakistan with the seven models', mv(sy(K7, 'pr36', 'recal')), H13['Pakistan, wheat, seven models']['mean'], tol=1e-4)
for n_, x in (('Pakistan, wheat, seven models', sy(K7, 'pr36', 'recal')), ('United States, wheat', cy_['wheat'][-13:]), ('United States, three crops', all_[-13:])):
    e_ = SCM.interval([v if abs(v) > 1e-6 else 0.0 for v in x])
    for i_ in (0, 1): chk(f'v1.28 2013 to 2025, {n_}: end {i_}', e_[i_], H13[n_]['ci90'][i_], tol=3e-3)
# (g) the trail of evidence: the registered checksums once more with another tool, and the order of the times
import hashlib
reg28 = [x.split() for x in open(UF_ + 'registered_checksums.txt')]; chk('v1.28 registered files with their checksum', sum(hashlib.sha256(open(B + '../' + f_, 'rb').read()).hexdigest() == h_ for h_, f_ in reg28), 21, tol=0.5); chk('v1.28 registered files as listed', sum(v == 'same' for v in N['evidence_trail']['registered files'].values()), 21, tol=0.5)
chk('v1.28 minutes from the registration to the first price file and to the start', [e['minutes after the registration'] for e in N['evidence_trail']['events']][1:3] == [52, 68], True, tol=0.5)

# ---- v1.29: after the review of v1.28 (docs/analysis_spec_v1.29.md)
# (a) the two tree models with the inputs of the U.S. test: the forecasts read again, every sale by the second program, for three sets of models
SI_, seven29 = N['same_inputs'], ('snaive', 'm0', 'sarima', 'ets', 'msar', 'lgbm', 'qrf'); sets29 = {'eleven': tuple(SCM.ELEVEN), 'seven': seven29, 'nine': seven29 + ('deepar', 'tft')}; tree29 = {'A': {}, 'B': {}}
with gzip_.open(B + 'same_inputs_forecasts.csv.gz', 'rt', newline='') as f_:
    for r in csv.DictReader(f_):
        m_, o = SCM.series[r['unique_id']], SCM.month(r['origin']); tree29[r['panel']].setdefault((m_, o, int(r['h'])), {})[r['model']] = sorted(math.log(float(r[f'q{p_:.2f}']) / SCM.price[(m_, o)]) for p_ in SCM.LEVELS)
def program29(members, names):
    # the second program from the recalibration on, with the average of the named models
    src_ = open(SCM.__file__, encoding='utf8').read(); P = types.ModuleType('second_chain_v129'); P.__dict__.update({k: v for k, v in SCM.__dict__.items() if not k.startswith('__')}); P.__file__ = SCM.__file__; P.members = members
    P.Q = {k: SCM.np.mean([v[n] for n in sorted(names)], axis=0) for k, v in members.items() if all(n in v for n in names)}; exec(compile(src_[src_.index(SN.MARK):], 'second_chain, second part', 'exec'), P.__dict__); return P
kept29 = {(r['ensemble'], r['trees'], r['market'], int(r['season'])): r for r in csv.DictReader(open(B + 'same_inputs_sales.csv'))}; prog29, sale29 = {}, {}
for p_ in ('stored', 'A', 'B'):
    mem = {k: {**v, **(tree29[p_][k] if p_ != 'stored' and k in tree29[p_] else {})} for k, v in SCM.members.items()}
    for set_, names in sets29.items(): P_ = prog29[(set_, p_)] = program29(mem, names); sale29[(set_, p_)] = {w: {c: P_.monthly_rule(w, *c) for c in cells} for w in W3}
chk('v1.29 same inputs: sales that differ between the two programs, of 1,620', sum(K_[w][c][0] != int(kept29[(*key_, *c)][f'k_{w}']) or abs(K_[w][c][1] - float(kept29[(*key_, *c)][f'V_{w}'])) > 1e-6 for key_, K_ in sale29.items() for w in W3 for c in cells), 0, tol=0.5)
for (set_, p_), K_ in sale29.items():
    for lab, a_, b_ in (('R - D', 'pr36', 'recal'), ('D - M', 'recal', 'median'), ('R - M', 'pr36', 'median')):
        d = {c: 100 * (K_[a_][c][1] - K_[b_][c][1]) for c in cells}; d = {c: v if abs(v) > 1e-6 else 0.0 for c, v in d.items()}; y = [mv([d[c] for c in cells if c[1] == s_]) for s_ in S]; iv = SCM.interval(y); t = SI_['contrasts'][set_][p_][lab]
        for q_, v in (('mean', mv(y)), ('gross', mv([mv([abs(d[c]) for c in cells if c[1] == s_]) for s_ in S])), ('without 2025', mv(y[:-1])), ('better', sum(v > 0 for v in d.values())), ('worse', sum(v < 0 for v in d.values())), ('sales that differ', sum(K_[a_][c][0] != K_[b_][c][0] for c in cells))): chk(f'v1.29 {set_}, trees {p_}, {lab}: {q_}', v, t[q_], tol=1e-4)
        for i_ in (0, 1): chk(f'v1.29 {set_}, trees {p_}, {lab}: end {i_}', iv[i_], t['ci90'][i_], tol=2e-3)
    if p_ != 'stored':
        K0 = sale29[(set_, 'stored')]; t = SI_['sales that move'][set_][p_]; d0, d1 = [{c for c in cells if z['pr36'][c][0] != z['recal'][c][0]} for z in (K0, K_)]
        for q_, v in (*((w, sum(K0[w][c][0] != K_[w][c][0] for c in cells)) for w in W3), ('R and D differ in both', len(d0 & d1)), ('only with the stored trees', len(d0 - d1)), ('only with the refitted trees', len(d1 - d0))): chk(f'v1.29 {set_}, trees {p_}: sales that move, {q_}', v, t[q_], tol=0.5)
src29 = {'eleven': prog29[('eleven', 'stored')], 'seven': prog29[('seven', 'stored')], 'seven A': prog29[('seven', 'A')], 'seven B': prog29[('seven', 'B')]}; far_ = 0
for c0, r0 in itertools.product(src29, repeat=2):
    A_, R_ = src29[c0], src29[r0]; own_, oth_ = A_.ratios, R_.ratios
    for m_ in ('Lahore', 'Multan'):
        got = {}
        for w in W3:
            A_.ratios = (lambda way, m, o, h: own_('median', m, o, h)) if w == 'median' else (lambda way, m, o, h, w=w: oth_(w, m, o, h) * float(own_('median', m, o, h)[0]) / float(oth_('median', m, o, h)[0]))
            got[w] = A_.monthly_rule(w, m_, 2025)
        A_.ratios = own_; t = SI_['sales of 2025'][m_][f'median of {c0}, risk of {r0}']; far_ += sum(MON[got[w][0]] != t[n_] for n_, w in col.items()); chk(f'v1.29 {m_} 2025, median of {c0}, risk of {r0}: R - D', 100 * (got['pr36'][1] - got['recal'][1]), t['R - D'], tol=1e-4)
chk('v1.29 Lahore and Multan in 2025: sale months that differ between the two programs, of 96', far_, 0, tol=0.5)
# (b) how far the results carry: months stored, a dearer month, the farmer's own price, single places. Pakistan from the second program, the United States from the stored sales
def carry29(lab, a, b_, rate, first, group, place, year, weight, t):
    # a, b_: {case: (month, value)}; rate, first: interest rate and calendar number of the harvest month; the price part of a value is the value plus the discounted storage cost
    f_ = lambda k, r: (1 + r) ** (-k / 12); g_ = lambda z, c: z[c][1] + 0.003 * z[c][0] * f_(z[c][0], rate[c]); w_ = weight; mon = [sum(w_[c] * z[c][0] for c in w_) for z in (a, b_)]
    chk(f'v1.29 {lab}: months stored', mon[0], t['months'][0], tol=1e-6); chk(f'v1.29 {lab}: months stored, the other', mon[1], t['months'][1], tol=1e-6); chk(f'v1.29 {lab}: more months', mon[0] - mon[1], t['more months'], tol=1e-6)
    chk(f'v1.29 {lab}: one point more a month', sum(w_[c] * (b_[c][0] * f_(b_[c][0], rate[c]) - a[c][0] * f_(a[c][0], rate[c])) for c in w_), t['one point more a month'], tol=1e-6); chg = [c for c in w_ if a[c][0] != b_[c][0]]; cell_ = {}
    chk(f'v1.29 {lab}: own price, independent', 5 * math.sqrt(sum(w_[c] ** 2 * (g_(a, c) ** 2 + g_(b_, c) ** 2) for c in chg)), t['noise']['independent'], tol=1e-6)
    for c in chg:
        for z, s1 in ((a, 1), (b_, -1)): k_ = (group[c], first[c] + z[c][0]); cell_[k_] = cell_.get(k_, 0) + s1 * w_[c] * g_(z, c)
    chk(f'v1.29 {lab}: own price, one shock a month', 5 * math.sqrt(sum(v * v for v in cell_.values())), t['noise']['one shock per crop and month'], tol=1e-6); by_ = {}
    for c in w_: v = 100 * (a[c][1] - b_[c][1]); by_.setdefault(place[c], []).append((v if abs(v) > 1e-6 else 0.0, a[c][0] != b_[c][0]))
    P_ = {u_: (len(x), 100 * mv([float(z[1]) for z in x]), mv([abs(z[0]) for z in x]), mv([z[0] for z in x])) for u_, x in by_.items()}
    for i_, q_ in enumerate(('harvests', 'different_pct', 'gross', 'net')): chk(f'v1.29 {lab}: single places, {q_}, largest difference', max(abs(P_[u_][i_] - t['by place'][u_][q_]) for u_ in P_), 0, tol=1e-4)
    for i_, q_ in ((1, 'different_pct'), (2, 'gross'), (3, 'net')):
        x = sorted(z[i_] for z in P_.values()); at = lambda p_: x[int(p_ * (len(x) - 1))] + (p_ * (len(x) - 1) % 1) * (x[min(int(p_ * (len(x) - 1)) + 1, len(x) - 1)] - x[int(p_ * (len(x) - 1))])
        for n_, v in (('min', x[0]), ('q25', at(0.25)), ('middle', at(0.5)), ('q75', at(0.75)), ('max', x[-1])): chk(f'v1.29 {lab}: single places, {q_}, {n_}', v, t['places'][q_][n_], tol=1e-4)
CY_, CU29 = N['carry'], N['us_carry']; PAIRS29 = (('R - D', 'pr36', 'recal'), ('D - M', 'recal', 'median'), ('R - M', 'pr36', 'median')); nm29 = {c: sum(x[1] == c[1] for x in cells) for c in cells}
for set_, KS_ in (('eleven', K11), ('seven', K7)):
    for lab, a_, b_ in PAIRS29:
        t = CY_['comparisons'][f'{lab}, {set_}']; carry29(f'Pakistan, {lab}, {set_}', KS_[a_], KS_[b_], {c: SCM.policy[SCM.month(f'{c[1]}-05')] + 0.05 for c in cells}, {c: SCM.month(f'{c[1]}-05') for c in cells}, {c: 'wheat' for c in cells}, {c: 'wfp_wheat_' + c[0] for c in cells}, None, {c: 1 / (13 * nm29[c]) for c in cells}, t)
        y = sy(KS_, a_, b_); chk(f'v1.29 Pakistan, {lab}, {set_}: standard error', st_.stdev([v if abs(v) > 1e-6 else 0.0 for v in y]) / math.sqrt(13), t['standard error over harvests'], tol=1e-5)
base29 = {r['unique_id']: int(r['base']) for r in csv.DictReader(open(UF_ + 'data/us_panel.csv'))}; ff29 = {}
with open(UF_ + 'data/fedfunds.csv') as f_:
    for r in csv.reader(f_):
        if r[0][:4].isdigit(): ff29[(int(r[0][:4]), int(r[0][5:7]))] = float(r[1]) / 100
z29 = {w: {k: (v[1], v[0]) for k, v in main_us(w).items()} for w in W3}; keys29 = list(z29['recal']); n29 = {}
for k in keys29: n29[(k[0], k[2])] = n29.get((k[0], k[2]), 0) + 1
for lab, a_, b_ in PAIRS29:
    t = CU29['comparisons'][lab]; carry29(f'U.S., {lab}', z29[a_], z29[b_], {k: ff29[(k[2], base29[k[1]])] + 0.05 for k in keys29}, {k: 12 * k[2] + base29[k[1]] - 1 for k in keys29}, {k: k[0] for k in keys29}, {k: k[1] for k in keys29}, None, {k: 1 / (42 * 3 * n29[(k[0], k[2])]) for k in keys29}, t)
    y = yearly_us(diff_us(main_us(a_), main_us(b_))); chk(f'v1.29 U.S., {lab}: standard error', st_.stdev(y) / math.sqrt(42), t['standard error over harvests'], tol=1e-5)
    rb29 = N['us_test']['all crops']; ends = [rb29['robustness'][f'{k_}|{a_} - {b_}']['ci90'] for k_ in ('base', 'expected utility, gamma 2', 'certainty equivalent by season', 'one-month lag', 'storage cost doubled', 'gamma 0', 'gamma 1', 'gamma 4', 'harvests 1984-2004', 'harvests 2005-2025')]
    ends += [v['ci90'] for k_, v in rb29['robustness'].items() if a_ == 'pr36' and 'errors' in k_ and 'SF' not in k_ and k_.endswith(f'- {b_}')] + [v[f'{a_} - {b_}']['ci90'] for v in rb29['single_models'].values()]; t = CU29['settings'][lab]
    for q_, v in (('settings', len(ends)), ('within the margin', sum(e_[0] > -1 and e_[1] < 1 for e_ in ends)), ('lowest end', min(e_[0] for e_ in ends)), ('highest end', max(e_[1] for e_ in ends))): chk(f'v1.29 U.S., {lab}: {q_}', v, t[q_], tol=1e-6)
    chk(f'v1.29 U.S., {lab}: settings without zero', sum(e_[0] > 0 or e_[1] < 0 for e_ in ends), len(t['without zero']), tol=0.5)
# (c) a perfect choice between two ways: the better value of every sale, less the better fixed way
for lab, a_, b_ in (('D - M', 'recal', 'median'), ('R - D', 'pr36', 'recal')):
    for set_, KS_ in (('eleven', K11), ('seven', K7)):
        lev = lambda f_: 100 * mv([mv([f_(c) for c in cells if c[1] == s_]) for s_ in S]); chk(f'v1.29 perfect choice, {lab}, {set_}', lev(lambda c: max(KS_[a_][c][1], KS_[b_][c][1])) - max(lev(lambda c: KS_[a_][c][1]), lev(lambda c: KS_[b_][c][1])), GN_['comparisons'][f'{lab}, {set_}']['perfect choice'], tol=1e-4)
    a, b2 = main_us(a_), main_us(b_); lev = lambda f_: 100 * mv(yearly_us({k: f_(k) for k in a})); chk(f'v1.29 perfect choice, {lab}, U.S.', lev(lambda k: max(a[k][0], b2[k][0])) - max(lev(lambda k: a[k][0]), lev(lambda k: b2[k][0])), UG_['comparisons'][lab]['states, crops, harvests']['perfect choice'], tol=1e-4)

# ---- v1.30: after three reviews of v1.29 (docs/analysis_spec_v1.30.md): the sales scored by the utility that chose them. Pakistan: every sale found again by the
# second program (second_chain.py) with a rule written here for any risk aversion. United States: gamma 1, 2 and 4 from the registered sales, gamma 3 and 5 and the discount
# rule by the second program (check_us.py). Yearly means, spreads and shares with plain Python; the U.S. intervals with other random signs and draws
UV30, UU30, np30 = N['utility'], N['us_utility'], SCM.np; G30 = (1, 2, 3, 4, 5); CON30 = (('D - M', 'recal', 'median'), ('R - M', 'pr36', 'median'), ('R - D', 'pr36', 'recal'), ('raw - M', 'raw', 'median'), ('S - M', 'one number', 'median'), ('S - D', 'one number', 'recal'))
def u30(v, g): return math.log(v) if g == 1 else (v ** (1 - g) - 1) / (1 - g)
def rule30(now, later, g):                                                       # now[k]: value of a sale in month k; later(k, j): values of waiting from k to j
    for k in range(8):
        if u30(now[k], g) >= max(float(np30.mean([u30(max(x, 1e-6), g) for x in later(k, j)])) if j is None else float(np30.mean((lambda z: np30.log(z) if g == 1 else (z ** (1 - g) - 1) / (1 - g))(np30.maximum(later(k, j), 1e-6)))) for j in range(k + 1, 9)): return k, now[k]
    return 8, now[8]
var30 = {}
def discount30(errs, o, h, g):                                                    # the discount rule: the variance of the errors of the last 36 months at this waiting time
    if (id(errs), o, h) not in var30: e = errs(o, h); m = sum(e) / len(e); var30[(id(errs), o, h)] = sum((x - m) ** 2 for x in e) / (len(e) - 1)
    return math.exp(-(g - 1) * var30[(id(errs), o, h)] / 2)
ePK = lambda o, h: [x for a, b_, x in SCM.errors[h] if b_ <= o and a > o - 36]
def pk30(way, m, s_, g):
    may = SCM.month(f'{s_}-05'); r = SCM.policy[may] + 0.05; R_ = [SCM.price[(m, may + k)] / SCM.price[(m, may)] for k in range(9)]; now = [float(SCM.net(R_[k], k, r)) for k in range(9)]
    q_ = (lambda o, h: SCM.ratios('median', m, o, h) * discount30(ePK, o, h, g)) if way == 'one number' else (lambda o, h: SCM.ratios(way, m, o, h))
    return rule30(now, lambda k, j: SCM.net(R_[k] * q_(may + k, j - k), j, r), g)
kept30 = {}
for r in csv.DictReader(open(B + 'utility_value_sales.csv')): kept30[(r['way'], int(r['gamma']), r['place'].replace('wfp_wheat_', ''), int(r['season']))] = (int(r['k']), float(r['V']))
P30 = {(w, g): {c: pk30(w, *c, g) for c in cells} for w in ('median', 'recal', 'pr36', 'raw', 'one number') for g in G30}
chk('v1.30 Pakistan: sales that differ between the two programs, of 1,500', sum(z[0] != kept30[(w, g, *c)][0] or abs(z[1] - kept30[(w, g, *c)][1]) > 1e-6 for (w, g), d in P30.items() for c, z in d.items()), 0, tol=0.5)
usC = {c_: CU_.Crop(c_) for c_ in CR_}; keptU = {}
with gzip_.open(UF_ + 'results/us_utility_sales.csv.gz', 'rt', newline='') as f_:
    for r in csv_.DictReader(f_): keptU.setdefault((r['way'], int(r['gamma'])), {})[(r['group'], r['place'], int(r['season']))] = (int(r['k']), float(r['V']))
eUS = {c_: (lambda C: lambda o, h: [float(x) for a, x in zip(*C.err[h]) if a + h <= o and a > o - 36])(C) for c_, C in usC.items()}
def us30(way, key, g):
    c_, u_, s_ = key; C = usC[c_]; t = 12 * s_ + C.harvest[u_] - 1; r = CU_.RATE[t]; R_ = [C.price[(u_, t + k)] / C.price[(u_, t)] for k in range(9)]; now = [float(CU_.net(R_[k], k, r)) for k in range(9)]
    q_ = (lambda o, h: C.ratios('median', u_, o, h) * discount30(eUS[c_], o, h, g)) if way == 'one number' else (lambda o, h: C.ratios(way, u_, o, h))
    return rule30(now, lambda k, j: CU_.net(R_[k] * q_(t + k, j - k), j, r), g)
for g in (1, 2, 4):
    for w in ('median', 'recal', 'pr36', 'raw'):
        a = ur_[('ens', 'B', 'base', str(g), w)]; chk(f'v1.30 U.S., gamma {g}, {w}: sales that are not the registered ones', sum(keptU[(w, g)][k][0] != v[1] or abs(keptU[(w, g)][k][1] - v[0]) > 1e-7 for k, v in a.items()), 0, tol=0.5)
far30 = sum(us30(w, k, g)[0] != keptU[(w, g)][k][0] for w, g in (('median', 3), ('recal', 3), ('pr36', 3), ('one number', 3), ('recal', 5), ('pr36', 5), ('one number', 5), ('one number', 2), ('one number', 4)) for k in keptU[(w, g)]); chk('v1.30 U.S.: sale months that differ between the two programs, of 15,912', far30, 0, tol=1.5)
yPK = lambda f_: [mv([f_[c] for c in cells if c[1] == s_]) for s_ in S]; K30 = {'Pakistan': (UV30, {k: d for k, d in P30.items()}, yPK), 'U.S.': (UU30, keptU, yearly_us)}
def tail30(d, w_):                                                                # weighted worst fifth and standard deviation
    left, tot = 0.2, 0.0
    for v, k in sorted((z[1], k) for k, z in d.items()):
        t = min(left, w_[k]); tot += t * v; left -= t
        if left <= 0: break
    m = sum(w_[k] * z[1] for k, z in d.items()); return 100 * (tot / 0.2 - 1), 100 * math.sqrt(sum(w_[k] * (z[1] - m) ** 2 for k, z in d.items()))
wPK = {c: 1 / (13 * nm29[c]) for c in cells}; wUS = {k: 1 / (42 * 3 * n29[(k[0], k[2])]) for k in keys29}
for land, (J30, D30, yr) in K30.items():
    y30 = {}
    for g in G30:
        t = J30['gamma'][str(g)]
        for lab, a_, b_ in CON30:
            a, b2 = D30[(a_, g)], D30[(b_, g)]; x = yr({k: 100 * (u30(a[k][1], g) - u30(b2[k][1], g)) for k in a}); m = yr({k: 100 * (a[k][1] - b2[k][1]) for k in a}); y30[(lab, g)] = [0.0 if abs(v) < 1e-9 else v for v in x]
            chk(f'v1.30 {land}, gamma {g}, {lab}: utility', mv(x), t['utility'][lab]['mean'], tol=1e-4); chk(f'v1.30 {land}, gamma {g}, {lab}: money', mv(m), t['money'][lab]['mean'], tol=1e-4)
            chk(f'v1.30 {land}, gamma {g}, {lab}: earlier', sum(a[k][0] < b2[k][0] for k in a), t['months'][lab]['earlier'], tol=0.5); chk(f'v1.30 {land}, gamma {g}, {lab}: later', sum(a[k][0] > b2[k][0] for k in a), t['months'][lab]['later'], tol=0.5)
            if any(y30[(lab, g)]):
                if land == 'Pakistan': ends = SCM.interval(y30[(lab, g)]); key_, tol_ = 'ci90', 3e-3
                else: e1, e2 = CU_.intervals(y30[(lab, g)]); ends = [min(e1[0], e2[0]), max(e1[1], e2[1])]; key_, tol_ = 'wide90', 0.03 + 0.03 * abs(t['utility'][lab]['wide90'][1])
                for i_ in (0, 1): chk(f'v1.30 {land}, gamma {g}, {lab}: end {i_}', ends[i_], t['utility'][lab][key_][i_], tol=tol_)
            else: nothing(f'v1.30 {land}, gamma {g}, {lab}', y30[(lab, g)], t['utility'][lab], 'ci90' if land == 'Pakistan' else 'wide90')
            q_ = sum(y30[(lab, g)]); n_ = len(x); two = [(q_ - x[i_] - x[j_]) / (n_ - 2) for i_ in range(n_) for j_ in range(i_)]; chk(f'v1.30 {land}, gamma {g}, {lab}: lowest mean without two harvests', min(two), t['utility'][lab]['without two harvests'][0], tol=1e-4); chk(f'v1.30 {land}, gamma {g}, {lab}: highest', max(two), t['utility'][lab]['without two harvests'][1], tol=1e-4)
        for w in ('median', 'recal', 'pr36', 'raw', 'one number'):
            tl, sd = tail30(D30[(w, g)], wPK if land == 'Pakistan' else wUS); chk(f'v1.30 {land}, gamma {g}, {w}: worst fifth', tl, t['tails'][w]['worst fifth'], tol=1e-4); chk(f'v1.30 {land}, gamma {g}, {w}: standard deviation', sd, t['tails'][w]['sd'], tol=1e-4)
            chk(f'v1.30 {land}, gamma {g}, {w}: utility over a harvest sale', mv(yr({k: 100 * u30(z[1], g) for k, z in D30[(w, g)].items()})), t['over a harvest sale'][w]['utility']['mean'], tol=1e-4)
    # one test over all five values: the signs of whole harvests change together
    np_ = np30; S_ = np_.array(list(itertools.product((1.0, -1.0), repeat=13))) if land == 'Pakistan' else np_.vstack([np_.ones(42), np_.random.default_rng(99).choice([-1.0, 1.0], size=(199999, 42))])
    for lab in ('D - M', 'R - M', 'R - D', 'S - M'):
        Y = np_.array([y30[(lab, g)] for g in G30]).T; n_ = len(Y); M30 = S_ @ Y / n_; V30 = ((Y ** 2).sum(0) - n_ * M30 ** 2) / (n_ - 1) / n_; T30 = np_.where(V30 > 1e-15, M30 / np_.sqrt(np_.maximum(V30, 1e-15)), 0.0); t = J30['one test over gamma 1 to 5'][lab]   # a gamma without any difference (the discount at gamma 1) has the t value zero; until v1.32 it was left out here and the comparison with it
        chk(f'v1.30 {land}, one test over gamma, {lab}: p, average', float((T30.mean(1) >= T30[0].mean() - 1e-9).mean()), t['p, average'], tol=0.004); chk(f'v1.30 {land}, one test over gamma, {lab}: p, largest', float((T30.max(1) >= T30[0].max() - 1e-9).mean()), t['p, largest'], tol=0.004)
    for g in ('2', '4'):
        for lab in ('D - M', 'R - M', 'R - D'):
            x = y30[(lab, int(g))]; i_ = max(range(len(x)), key=lambda z: abs(x[z] - mv(x))); o = J30['parts'][g][lab]; chk(f'v1.30 {land}, gamma {g}, {lab}: without the harvest farthest from the mean', mv(x[:i_] + x[i_ + 1:]), o['without the harvest farthest from the mean']['mean'], tol=1e-4)
            if land == 'U.S.':
                chk(f'v1.30 U.S., gamma {g}, {lab}: 1984 to 2004', mv(x[:21]), o['1984 to 2004']['mean'], tol=1e-4); chk(f'v1.30 U.S., gamma {g}, {lab}: 2005 to 2025', mv(x[21:]), o['2005 to 2025']['mean'], tol=1e-4); a_, b_ = {c30[0]: c30[1:] for c30 in CON30}[lab]
                for c_ in CR_: chk(f'v1.30 U.S., gamma {g}, {lab}: {c_}', mv(yearly_us({k: 100 * (u30(D30[(a_, int(g))][k][1], int(g)) - u30(D30[(b_, int(g))][k][1], int(g))) for k in keys29 if k[0] == c_}, (c_,))), o[c_]['mean'], tol=1e-4)
# after the third review (part 7 of the same file): sure amounts with samples of whole harvests (counts of the harvests drawn, other draws), the choice of a month apart from its
# value, the gain at 4 minus the gain at 2, the planned grid with gamma 0, one place at a time, the discount against the distribution, one harvest left out
def sure30(m, g): return math.exp(m) if g == 1 else (1 + (1 - g) * m) ** (1 / (1 - g))
def ends30(land, y, o, what, more=1.0):
    y = [0.0 if abs(v) < 1e-9 else v for v in y]; chk(f'v1.30 {land}, {what}', mv(y), o['mean'], tol=1e-4)
    if land == 'Pakistan': ends, key_, tol_ = SCM.interval(y), 'ci90', 3e-3 * more
    else: e1, e2 = CU_.intervals(y); ends, key_, tol_ = [min(e1[0], e2[0]), max(e1[1], e2[1])], 'wide90', 0.03 + 0.03 * abs(o['wide90'][1])
    for i_ in (0, 1): chk(f'v1.30 {land}, {what}: end {i_}', ends[i_], o[key_][i_], tol=tol_)
def drawn30(n, size, draws, rng):                                                 # how often every harvest is drawn, in blocks of neighbors around a circle
    if size == 1: return rng.multinomial(n, [1 / n] * n, size=draws).astype(float)
    C = np30.zeros((draws, n)); left = n
    while left > 0:
        a = rng.integers(0, n, draws)
        for t in range(min(size, left)): C[np30.arange(draws), (a + t) % n] += 1
        left -= size
    return C
for land, (J30, D30, yr) in K30.items():
    n_ = 13 if land == 'Pakistan' else 42; Yu = {(w, g): yr({k: u30(z[1], g) for k, z in D30[(w, g)].items()}) for w in ('median', 'recal', 'pr36', 'raw', 'one number') for g in G30}; O = J30['sure amounts']
    for g in G30:
        for lab, a_, b_ in CON30: chk(f'v1.30 {land}, gamma {g}, {lab}: sure amount', 100 * (sure30(mv(Yu[(a_, g)]), g) - sure30(mv(Yu[(b_, g)]), g)), O[str(g)][lab]['difference'], tol=1e-4)
    for size in ((1, 2, 3) if land == 'Pakistan' else (1, 2, 3, 5, 7)):
        C = drawn30(n_, size, 60000, np30.random.default_rng(70 + size)); W = {k: C @ np30.array(y) / n_ for k, y in Yu.items()}; W = {k: np30.exp(m) if k[1] == 1 else (1 + (1 - k[1]) * m) ** (1 / (1 - k[1])) for k, m in W.items()}
        for g in G30:
            for lab, a_, b_ in CON30:
                e = np30.percentile(100 * (W[(a_, g)] - W[(b_, g)]), (5, 95)); o = O[str(g)][lab]['range'][str(size)]
                for i_ in (0, 1): chk(f'v1.30 {land}, gamma {g}, {lab}: sure amount, blocks of {size}, end {i_}', float(e[i_]), o[i_], tol=0.01 + 0.03 * (o[1] - o[0]))
    gain30 = lambda a, b: yr({k: 100 * (u30(D30[('recal', a)][k][1], b) - u30(D30[('median', a)][k][1], b)) for k in D30[('recal', a)]})
    for a in (1, 2, 4):
        for b in (1, 2, 4): ends30(land, gain30(a, b), J30['chosen at (first), valued at (second)'][f'{a}, {b}'], f'chosen at {a}, valued at {b}')
    ends30(land, [x - z for x, z in zip(gain30(4, 4), gain30(2, 4))], J30['advice of gamma 4 minus advice of gamma 2, valued at 4'], 'advice of 4 minus advice of 2'); ends30(land, [x - z for x, z in zip(gain30(4, 4), gain30(2, 2))], J30['gain at gamma 4 minus gain at gamma 2'], 'gain at 4 minus gain at 2')
    if land == 'Pakistan': zero = [100 * (a - b) for a, b in zip(*[yPK({c: pk30(w, *c, 0)[1] for c in cells}) for w in ('recal', 'median')])]
    else: rz, mz = ur_[('ens', 'B', 'base', '0', 'recal')], ur_[('ens', 'B', 'base', '0', 'median')]; zero = yearly_us({k: 100 * (rz[k][0] - mz[k][0]) for k in keys29})
    ends30(land, zero, J30['planned grid']['gamma 0'], 'gamma 0'); ends30(land, [(-1.75 * a - 0.75 * b + 0.25 * c + 2.25 * d) / 8.75 for a, b, c, d in zip(zero, gain30(1, 1), gain30(2, 2), gain30(4, 4))], J30['planned grid']['slope over gamma 0, 1, 2, 4'], 'slope over the planned grid')
    for g in (1, 2, 4):
        for lab, a_, b_ in CON30:
            if lab not in ('D - M', 'R - M', 'S - M'): continue
            crops = {}
            for w, sign in ((a_, 1), (b_, -1)):
                by = {}
                for k, z in D30[(w, g)].items(): by.setdefault(k[:-1], []).append(u30(z[1], g))
                for pl, x in by.items(): crops.setdefault(pl[0] if len(pl) == 2 else 'wheat', []).append(sign * 100 * sure30(mv(x), g))
            chk(f'v1.30 {land}, gamma {g}, {lab}: one place at a time', mv([2 * mv(x) for x in crops.values()]), J30['one place at a time'][str(g)][lab], tol=1e-4)
    w_ = wPK if land == 'Pakistan' else wUS
    for g in G30:
        a, b, o = D30[('one number', g)], D30[('recal', g)], J30['discount against distribution'][str(g)]; d = {k: a[k][1] - b[k][1] for k in a}; f = {k: a[k][0] != b[k][0] for k in a}; share = sum(w_[k] for k in a if f[k])
        for name, v in (('sales in different months', sum(f.values())), ('different, percent', 100 * share), ('gross', 100 * sum(w_[k] * abs(d[k]) for k in a)), ('distance when different', 100 * sum(w_[k] * abs(d[k]) for k in a) / share), ('net', 100 * sum(w_[k] * d[k] for k in a))): chk(f'v1.30 {land}, gamma {g}, discount against distribution: {name}', v, o[name], tol=1e-3)
    o = J30['D - M without the harvest that matters most at gamma 4']; y = gain30(4, 4); i = max(range(n_), key=lambda z: abs(y[z] - mv(y))); chk(f'v1.30 {land}: the harvest that matters most', (S[i] if land == 'Pakistan' else 1984 + i), o['harvest'], tol=0.1)
    for g in G30: y = gain30(g, g); chk(f'v1.30 {land}, gamma {g}: D - M without it', mv(y[:i] + y[i + 1:]), o[str(g)], tol=1e-4)
for w, v in UU30['wheat, harvest of 2008, gamma 4: money over a harvest sale'].items(): chk(f'v1.30 U.S., wheat of 2008: {w}', sum(k[0] == 'wheat' and k[2] == 2008 for k in keptU[('median', 4)]) if w == 'states' else 100 * (mv([z[1] for k, z in keptU[(w, 4)].items() if k[0] == 'wheat' and k[2] == 2008]) - 1), v, tol=1e-4)
DERIVED_ = B + '../data/derived/'; rows30 = list(csv.DictReader(open(DERIVED_ + 'colab_panel.csv'))); off30 = {(r['market'], r['month']): float(r['rs40']) for r in csv.DictReader(open(DERIVED_ + 'pbs_wholesale_wheat.csv')) if r['rs40']}
for c, o in N['data']['wfp_vs_pbs_all_months'].items():
    x = sorted(100 * (float(r['y']) / off30[(c, r['ds'][:7])] - 1) for r in rows30 if r['unique_id'] == f'wfp_wheat_{c}' and r['y'] and (c, r['ds'][:7]) in off30); chk(f'v1.30 retail over wholesale, all months, {c}: mean', mv(x), o['mean'], tol=1e-4); chk(f'v1.30 retail over wholesale, all months, {c}: median', st_.median(x), o['median'], tol=1e-4); chk(f'v1.30 retail over wholesale, all months, {c}: months', len(x), o['months'], tol=0.1)
# benchmarks without a forecast, the spread times a factor, the noise level and the score of a normal distribution
def path30(key):
    if len(key) == 2: may = SCM.month(f'{key[1]}-05'); return [float(SCM.net(SCM.price[(key[0], may + k)] / SCM.price[(key[0], may)], k, SCM.policy[may] + 0.05)) for k in range(9)]
    C = usC[key[0]]; t = 12 * key[2] + C.harvest[key[1]] - 1; return [float(CU_.net(C.price[(key[1], t + k)] / C.price[(key[1], t)], k, CU_.RATE[t])) for k in range(9)]
for land, (J30, D30, yr) in K30.items():
    V30 = {k: path30(k) for k in D30[('median', 2)]}
    for name, f_ in (('thirds', lambda v: (v[0] + v[4] + v[8]) / 3), ('equal parts', lambda v: sum(v) / 9)):
        for g in G30: chk(f'v1.30 {land}, {name}, gamma {g}: utility', mv(yr({k: 100 * u30(f_(v), g) for k, v in V30.items()})), J30['gamma'][str(g)]['benchmarks'][name]['over a harvest sale']['utility']['mean'], tol=1e-4)
        chk(f'v1.30 {land}, {name}: money', mv(yr({k: 100 * (f_(v) - 1) for k, v in V30.items()})), J30['gamma']['2']['benchmarks'][name]['over a harvest sale']['money']['mean'], tol=1e-4)
cal30 = {(c_, u_, s_): V[1] for (c_, u_, s_), V in {k: (0, path30(k)[US_['all crops']['calendar']['month_by_season'][k[0]][str(k[2])]]) for k in keys29}.items()}
for g in G30: chk(f'v1.30 U.S., best past month, gamma {g}: utility', mv(yearly_us({k: 100 * u30(v, g) for k, v in cal30.items()})), UU30['gamma'][str(g)]['benchmarks']['best past month']['over a harvest sale']['utility']['mean'], tol=1e-4)
lagM = ur_[('ens', 'B', 'lag', '2', 'median')]; chk('v1.30 U.S., median a month before over the best past month', mv(yearly_us({k: 100 * (lagM[k][0] - cal30[k]) for k in keys29})), UU30['median a month before the sale']['best past month']['money']['mean'], tol=1e-4); chk('v1.30 U.S., median a month before over a harvest sale', mv(yearly_us({k: 100 * (lagM[k][0] - 1) for k in keys29})), UU30['median a month before the sale']['harvest sale']['money']['mean'], tol=1e-4)
def wide30(m, s_, g, c30):
    may = SCM.month(f'{s_}-05'); r = SCM.policy[may] + 0.05; R_ = [SCM.price[(m, may + k)] / SCM.price[(m, may)] for k in range(9)]
    def later(k, j): q = SCM.np.round(SCM.Q[(m, may + k, j - k)], 5); return SCM.net(R_[k] * SCM.np.exp(SCM.hundred(q[9] + c30 * (q - q[9]))), j, r)
    return rule30([float(SCM.net(R_[k], k, r)) for k in range(9)], later, g)
for c30 in (0.5, 1.25, 2):
    for g in (2, 4): d = {c: wide30(*c, g, c30) for c in cells}; chk(f'v1.30 Pakistan, spread times {c30}, gamma {g}', mv(yPK({c: 100 * (u30(d[c][1], g) - u30(P30[("median", g)][c][1], g)) for c in cells})), UV30['spread'][f'{c30:g}'][str(g)]['mean'], tol=1e-4)
rng30 = np30.random.default_rng(5); sh30 = []
for _ in range(60):
    e30 = {}; n30 = lambda key: e30.setdefault(key, float(rng30.normal(0, 0.01)))
    def shifted(m, s_):
        may = SCM.month(f'{s_}-05'); r = SCM.policy[may] + 0.05; R_ = [SCM.price[(m, may + k)] / SCM.price[(m, may)] for k in range(9)]
        return rule30([float(SCM.net(R_[k], k, r)) for k in range(9)], lambda k, j: SCM.net(R_[k] * math.exp(n30((m, may + k))) * SCM.ratios('recal', m, may + k, j - k), j, r), 2)
    d = {c: shifted(*c) for c in cells}; b2 = P30[('recal', 2)]; sh30.append((100 * mv(yPK({c: float(d[c][0] != b2[c][0]) for c in cells})), 100 * mv(yPK({c: abs(d[c][1] - b2[c][1]) for c in cells}))))
chk('v1.30 Pakistan, noise of one percent, other draws: percent that differ', mv([x[0] for x in sh30]), UV30['noise']['0.01']['different, percent'], tol=3); chk('v1.30 Pakistan, noise of one percent, other draws: gross', mv([x[1] for x in sh30]), UV30['noise']['0.01']['gross'], tol=0.35)
for land, (J30, D30, yr) in K30.items():
    a, b2 = D30[('pr36', 2)], D30[('recal', 2)]; chk(f'v1.30 {land}, R - D next to the noise: percent that differ', 100 * mv(yr({k: float(a[k][0] != b2[k][0]) for k in a})), J30['noise']['R - D']['different, percent'], tol=1e-4); chk(f'v1.30 {land}, R - D next to the noise: gross', 100 * mv(yr({k: abs(a[k][1] - b2[k][1]) for k in a})), J30['noise']['R - D']['gross'], tol=1e-4)
g3 = np30.random.default_rng(3).standard_normal(400000)
for c30, v in UU30['score of a normal distribution over its median, percent better'].items():                # simulated instead of computed
    z30 = [st_.NormalDist().inv_cdf(p_) for p_ in SCM.LEVELS]; s30 = mv([2 * float(np30.mean(np30.maximum(p_ * (g3 - float(c30) * z), (p_ - 1) * (g3 - float(c30) * z)))) for p_, z in zip(SCM.LEVELS, z30)]); chk(f'v1.30 score of a normal distribution with {c30} times the right spread', 100 * (1 - s30 / float(np30.mean(np30.abs(g3)))), v, tol=0.3)

# ---- v1.31: after a review of v1.30 (docs/analysis_spec_v1.31.md): all past errors like the other ways, plans that spread the sale, the crop as a part of wealth.
# The sales with all past errors come from the second programs (gamma 1, 2 and 4 in the United States from the registered sales); plans and wealth with plain Python
import re  # noqa: E402
CON31 = (('A - M', 'pr', 'median'), ('A - D', 'pr', 'recal'), ('R - A', 'pr36', 'pr')); D31 = {'Pakistan': dict(K30['Pakistan'][1]), 'U.S.': K30['U.S.'][1]}
for g in G30: D31['Pakistan'][('pr', g)] = {c: pk30('pr', *c, g) for c in cells}
chk('v1.31 Pakistan, all past errors: sales that differ between the two programs, of 300', sum(z[0] != kept30[('pr', g, *c)][0] or abs(z[1] - kept30[('pr', g, *c)][1]) > 1e-6 for g in G30 for c, z in D31['Pakistan'][('pr', g)].items()), 0, tol=0.5)
far31 = 0
for g in (1, 2, 4): a = ur_[('ens', 'B', 'base', str(g), 'pr')]; far31 += sum(keptU[('pr', g)][k][0] != v[1] or abs(keptU[('pr', g)][k][1] - v[0]) > 1e-7 for k, v in a.items())
chk('v1.31 U.S., all past errors: sales that are not the registered ones', far31, 0, tol=0.5); chk('v1.31 U.S., all past errors, gamma 3 and 5: sale months that differ between the two programs, of 3,536', sum(us30('pr', k, g)[0] != keptU[('pr', g)][k][0] for g in (3, 5) for k in keptU[('pr', g)]), 0, tol=1.5)
def ends31(land, y, o, what):                                                     # mean and both ends of the interval
    y = [0.0 if abs(v) < 1e-9 else v for v in y]; chk(f'v1.31 {land}, {what}', mv(y), o['mean'], tol=1e-4)
    if nothing(f'v1.31 {land}, {what}', y, o, 'ci90' if land == 'Pakistan' else 'wide90', land != 'Pakistan' or len(y) == 13): return            # the second program's sign patterns are made for 13 harvests
    if land == 'Pakistan': ends, key_, tol_ = SCM.interval(y), 'ci90', 3e-3
    else: e1, e2 = CU_.intervals(y); ends, key_, tol_ = [min(e1[0], e2[0]), max(e1[1], e2[1])], 'wide90', 0.03 + 0.03 * abs(o['wide90'][1])
    for i_ in (0, 1): chk(f'v1.31 {land}, {what}: end {i_}', ends[i_], o[key_][i_], tol=tol_)
def rule31(now, later, u):                                                       # the monthly rule with any utility u
    for k in range(8):
        if u(now[k]) >= max(float(np30.mean(u(np30.maximum(later(k, j), 1e-6)))) for j in range(k + 1, 9)): return now[k]
    return now[8]
for land, (J31, _, yr) in K30.items():
    D, y31 = D31[land], {}; w_ = wPK if land == 'Pakistan' else wUS
    for g in G30:
        t = J31['gamma'][str(g)]
        for lab, a_, b_ in CON31:
            a, b2 = D[(a_, g)], D[(b_, g)]; y31[(lab, g)] = x = yr({k: 100 * (u30(a[k][1], g) - u30(b2[k][1], g)) for k in a}); ends31(land, x, t['utility'][lab], f'gamma {g}, {lab}: utility'); chk(f'v1.31 {land}, gamma {g}, {lab}: money', mv(yr({k: 100 * (a[k][1] - b2[k][1]) for k in a})), t['money'][lab]['mean'], tol=1e-4)
            chk(f'v1.31 {land}, gamma {g}, {lab}: earlier', sum(a[k][0] < b2[k][0] for k in a), t['months'][lab]['earlier'], tol=0.5); chk(f'v1.31 {land}, gamma {g}, {lab}: later', sum(a[k][0] > b2[k][0] for k in a), t['months'][lab]['later'], tol=0.5)
            n_ = len(x); two = [(sum(x) - x[i_] - x[j_]) / (n_ - 2) for i_ in range(n_) for j_ in range(i_)]; chk(f'v1.31 {land}, gamma {g}, {lab}: lowest mean without two harvests', min(two), t['utility'][lab]['without two harvests'][0], tol=1e-4); chk(f'v1.31 {land}, gamma {g}, {lab}: highest', max(two), t['utility'][lab]['without two harvests'][1], tol=1e-4)
        tl, sd = tail30(D[('pr', g)], w_); chk(f'v1.31 {land}, gamma {g}, all past errors: worst fifth', tl, t['tails']['pr']['worst fifth'], tol=1e-4); chk(f'v1.31 {land}, gamma {g}, all past errors: standard deviation', sd, t['tails']['pr']['sd'], tol=1e-4)
        chk(f'v1.31 {land}, gamma {g}, all past errors: utility over a harvest sale', mv(yr({k: 100 * u30(z[1], g) for k, z in D[('pr', g)].items()})), t['over a harvest sale']['pr']['utility']['mean'], tol=1e-4)
    S_ = np30.array(list(itertools.product((1.0, -1.0), repeat=13))) if land == 'Pakistan' else np30.vstack([np30.ones(42), np30.random.default_rng(131).choice([-1.0, 1.0], size=(199999, 42))])
    for lab, *_ in CON31:
        Y = np30.array([y31[(lab, g)] for g in G30]).T; n_ = len(Y); M30 = S_ @ Y / n_; T30 = M30 / np30.sqrt(((Y ** 2).sum(0) - n_ * M30 ** 2) / (n_ - 1) / n_); t = J31['one test over gamma 1 to 5'][lab]
        chk(f'v1.31 {land}, one test over gamma, {lab}: p, average', float((T30.mean(1) >= T30[0].mean() - 1e-9).mean()), t['p, average'], tol=0.004); chk(f'v1.31 {land}, one test over gamma, {lab}: p, largest', float((T30.max(1) >= T30[0].max() - 1e-9).mean()), t['p, largest'], tol=0.004)
    for g in (2, 4):
        x = y31[('A - M', g)]; o = J31['parts'][str(g)]['A - M']; i_ = max(range(len(x)), key=lambda z: abs(x[z] - mv(x))); ends31(land, x[:i_] + x[i_ + 1:], o['without the harvest farthest from the mean'], f'gamma {g}, A - M without the harvest farthest from the mean')
        if land == 'U.S.':
            chk(f'v1.31 U.S., gamma {g}, A - M: 2008', x[2008 - 1984], o['by harvest']['2008'], tol=1e-4); ends31(land, x[:21], o['1984 to 2004'], f'gamma {g}, A - M, 1984 to 2004'); ends31(land, x[21:], o['2005 to 2025'], f'gamma {g}, A - M, 2005 to 2025')
            for c_ in CR_: ends31(land, yearly_us({k: 100 * (u30(D[('pr', g)][k][1], g) - u30(D[('median', g)][k][1], g)) for k in keys29 if k[0] == c_}, (c_,)), o[c_], f'gamma {g}, A - M, {c_}')
        crops = {}
        for w, sign in (('pr', 1), ('median', -1)):
            by = {}
            for k, z in D[(w, g)].items(): by.setdefault(k[:-1], []).append(u30(z[1], g))
            for pl, x in by.items(): crops.setdefault(pl[0] if len(pl) == 2 else 'wheat', []).append(sign * 100 * sure30(mv(x), g))
        chk(f'v1.31 {land}, gamma {g}, A - M: one place at a time', mv([2 * mv(x) for x in crops.values()]), J31['one place at a time'][str(g)]['A - M'], tol=1e-4)
    n_ = 13 if land == 'Pakistan' else 42; Yu = {(w, g): yr({k: u30(z[1], g) for k, z in D[(w, g)].items()}) for w in ('median', 'recal', 'pr36', 'pr') for g in G30}; O = J31['sure amounts']
    for size in ((1, 3) if land == 'Pakistan' else (1, 7)):
        C = drawn30(n_, size, 60000, np30.random.default_rng(170 + size)); W = {k: C @ np30.array(y) / n_ for k, y in Yu.items()}; W = {k: np30.exp(m) if k[1] == 1 else (1 + (1 - k[1]) * m) ** (1 / (1 - k[1])) for k, m in W.items()}
        for g in G30:
            for lab, a_, b_ in CON31:
                e = np30.percentile(100 * (W[(a_, g)] - W[(b_, g)]), (5, 95)); o = O[str(g)][lab]['range'][str(size)]; chk(f'v1.31 {land}, gamma {g}, {lab}: sure amount', 100 * (sure30(mv(Yu[(a_, g)]), g) - sure30(mv(Yu[(b_, g)]), g)), O[str(g)][lab]['difference'], tol=1e-4)
                for i_ in (0, 1): chk(f'v1.31 {land}, gamma {g}, {lab}: sure amount, blocks of {size}, end {i_}', float(e[i_]), o[i_], tol=0.01 + 0.03 * (o[1] - o[0]))
    # plans without a forecast
    V31 = {k: path30(k) for k in D[('median', 2)]}
    if land == 'Pakistan': best31 = {k: v[UV30['best past month'][str(k[1])]] for k, v in V31.items()}
    else: best31 = cal30
    for name, q in J31['plans that spread the sale']['4'].items():
        first = re.match(r'equal parts in the first (\d) months', name); f_ = (lambda k, v, n=int(first[1]): sum(v[:n]) / n) if first else {'thirds in months 1, 5 and 9': lambda k, v: (v[0] + v[4] + v[8]) / 3, 'halves in months 1 and 5': lambda k, v: (v[0] + v[4]) / 2, 'halves in months 1 and 9': lambda k, v: (v[0] + v[8]) / 2, 'best past month': lambda k, v: best31[k], 'halves at harvest and in the best past month': lambda k, v: (v[0] + best31[k]) / 2}[name]
        p_ = {k: f_(k, v) for k, v in V31.items()}
        for g in G30:
            o = J31['plans that spread the sale'][str(g)][name]; ends31(land, yr({k: 100 * u30(v, g) for k, v in p_.items()}), o['over a harvest sale']['utility'], f'gamma {g}, {name}, over a harvest sale'); chk(f'v1.31 {land}, gamma {g}, {name}: worst fifth', tail30({k: (0, v) for k, v in p_.items()}, w_)[0], o['worst fifth'], tol=1e-4)
            for w in ('recal', 'pr', 'pr36', 'one number', 'median'):
                x = yr({k: 100 * (u30(D[(w, g)][k][1], g) - u30(p_[k], g)) for k in p_})
                if g in (2, 4) and w in ('recal', 'pr'): ends31(land, x, o[f'{w} over it']['utility'], f'gamma {g}, {w} over {name}')
                else: chk(f'v1.31 {land}, gamma {g}, {w} over {name}', mv(x), o[f'{w} over it']['utility']['mean'], tol=1e-4)
    # the crop as a part of wealth: the farmer has 1 - s + s V
    for rho, s in (((2, 0.5), (4, 0.5), (4, 0.25), (6, 1), (6, 0.5)) if land == 'Pakistan' else ((4, 0.5), (4, 0.25), (6, 0.5))):
        u = lambda v: ((1 - s + s * v) ** (1 - rho) - 1) / (1 - rho) / s; T31 = {}
        for w in ('median', 'recal', 'pr'):
            T31[w] = {}
            for key in D[('median', 2)]:
                if land == 'Pakistan': m, s_ = key; t0 = SCM.month(f'{s_}-05'); r = SCM.policy[t0] + 0.05; R_ = [SCM.price[(m, t0 + k)] / SCM.price[(m, t0)] for k in range(9)]; later = lambda k, j: SCM.net(R_[k] * SCM.ratios(w, m, t0 + k, j - k), j, r)
                else: c_, m, s_ = key; C = usC[c_]; t0 = 12 * s_ + C.harvest[m] - 1; r = CU_.RATE[t0]; R_ = [C.price[(m, t0 + k)] / C.price[(m, t0)] for k in range(9)]; later = lambda k, j: CU_.net(R_[k] * C.ratios(w, m, t0 + k, j - k), j, r)
                T31[w][key] = 100 * float(u(rule31(V31[key], later, u)))
        for lab, w in (('D - M', 'recal'), ('A - M', 'pr')): ends31(land, yr({k: T31[w][k] - T31['median'][k] for k in T31[w]}), J31['the crop as a part of wealth'][str(rho)][f'{s:g}'][lab], f'risk aversion {rho} over wealth, share {s:g}, {lab}')

# ---- v1.32: after a second review of v1.30 (docs/analysis_spec_v1.32.md): every decision a month before the sale, by utility; the distribution against the simpler descriptions, one
# harvest at a time. The earlier sales are found again by the second programs with a rule written here; for gamma 2 in the United States three of the five ways are also in the registered run
def lag32(R_, r, later, net, g):                                                  # later(k, j): price ratios of month j against the month before month k, on the forecast issued then
    now = [float(net(R_[k], k, r)) for k in range(9)]
    for k in range(8):
        first = later(0, 0) if k == 0 else 1.0; base = 1.0 if k == 0 else R_[k - 1]                        # in the harvest month the storage cost is a share of its expected price
        val = [float(np30.mean((lambda z: np30.log(z) if g == 1 else (z ** (1 - g) - 1) / (1 - g))(np30.maximum(net(base * later(k, j) / first, j, r) * first, 1e-6)))) for j in range(k, 9)]
        if val[0] >= max(val[1:]): return k, now[k]
    return 8, now[8]
def pk32(way, m, s_, g):
    may = SCM.month(f'{s_}-05'); q_ = (lambda o, h: SCM.ratios('median', m, o, h) * discount30(ePK, o, h, g)) if way == 'one number' else (lambda o, h: SCM.ratios(way, m, o, h))
    return lag32([SCM.price[(m, may + k)] / SCM.price[(m, may)] for k in range(9)], SCM.policy[may] + 0.05, lambda k, j: q_(may + k - 1, j - k + 1), SCM.net, g)
def us32(way, key, g):
    c_, u_, s_ = key; C = usC[c_]; t = 12 * s_ + C.harvest[u_] - 1; q_ = (lambda o, h: C.ratios('median', u_, o, h) * discount30(eUS[c_], o, h, g)) if way == 'one number' else (lambda o, h: C.ratios(way, u_, o, h))
    return lag32([C.price[(u_, t + k)] / C.price[(u_, t)] for k in range(9)], CU_.RATE[t], lambda k, j: q_(t + k - 1, j - k + 1), CU_.net, g)
W32 = ('median', 'recal', 'pr36', 'pr', 'one number'); C32 = (('D - M', 'recal', 'median'), ('R - M', 'pr36', 'median'), ('A - M', 'pr', 'median'), ('S - M', 'one number', 'median'), ('R - D', 'pr36', 'recal'), ('A - D', 'pr', 'recal'), ('S - D', 'one number', 'recal'))
L32 = {'Pakistan': {(w, g): {c: pk32(w, *c, g) for c in cells} for w in W32 for g in (2, 4)}, 'U.S.': {(w, g): {k: us32(w, k, g) for k in keys29} for w in W32 for g in (2, 4)}}
chk('v1.32 U.S., a month before, gamma 2: sales that are not the registered ones, of 5,304', sum(L32['U.S.'][(w, 2)][k][0] != v[1] or abs(L32['U.S.'][(w, 2)][k][1] - v[0]) > 1e-7 for w in ('median', 'recal', 'pr36') for k, v in ur_[('ens', 'B', 'lag', '2', w)].items()), 0, tol=0.5)
def ends32(land, y, o, what):                                                     # mean and both ends of the interval
    y = [0.0 if abs(v) < 1e-9 else v for v in y]; chk(f'v1.32 {land}, {what}', mv(y), o['mean'], tol=1e-4)
    if nothing(f'v1.32 {land}, {what}', y, o, 'ci90' if land == 'Pakistan' else 'wide90', land != 'Pakistan' or len(y) == 13): return
    if land == 'Pakistan': ends, key_, tol_ = SCM.interval(y), 'ci90', 3e-3
    else: e1, e2 = CU_.intervals(y); ends, key_, tol_ = [min(e1[0], e2[0]), max(e1[1], e2[1])], 'wide90', 0.03 + 0.03 * abs(o['wide90'][1])
    for i_ in (0, 1): chk(f'v1.32 {land}, {what}: end {i_}', ends[i_], o[key_][i_], tol=tol_)
for land, (J32, _, yr) in K30.items():
    D = D31[land]; L = L32[land]; T = J32['every decision a month before the sale']
    for g in (2, 4):
        o = T[str(g)]; Yb = {w: yr({k: 100 * u30(z[1], g) for k, z in D[(w, g)].items()}) for w in W32}; Yn = {w: yr({k: 100 * u30(z[1], g) for k, z in L[(w, g)].items()}) for w in W32}
        for w in W32:
            ends32(land, Yn[w], o['over a harvest sale'][w]['utility'], f'a month before, gamma {g}, {w} over a harvest sale'); ends32(land, [a - b for a, b in zip(Yn[w], Yb[w])], o['over a harvest sale'][w]['change'], f'change of it, gamma {g}, {w}')
            chk(f'v1.32 {land}, a month before, gamma {g}, {w} over a harvest sale: money', mv(yr({k: 100 * (z[1] - 1) for k, z in L[(w, g)].items()})), o['over a harvest sale'][w]['money']['mean'], tol=1e-4)
            byh = J32['over a harvest sale, by harvest'][str(g)][w]; chk(f'v1.32 {land}, gamma {g}, {w} over a harvest sale, harvest by harvest: largest difference', max(abs(a - byh[str(s_)]) for a, s_ in zip(Yb[w], range(2013 if land == 'Pakistan' else 1984, 2026))), 0, tol=1e-6)
        for lab, a_, b_ in C32:
            x, z = [p_ - q_ for p_, q_ in zip(Yn[a_], Yn[b_])], [p_ - q_ for p_, q_ in zip(Yb[a_], Yb[b_])]; ends32(land, x, o['between the ways'][lab]['utility'], f'a month before, gamma {g}, {lab}'); ends32(land, [p_ - q_ for p_, q_ in zip(x, z)], o['between the ways'][lab]['change'], f'change of it, gamma {g}, {lab}')
            if lab in ('S - D', 'A - D'):
                t = J32['parts'][str(g)][lab]; i_ = max(range(len(z)), key=lambda q_: abs(z[q_] - mv(z))); first_ = 2013 if land == 'Pakistan' else 1984; chk(f'v1.32 {land}, gamma {g}, {lab}: harvest farthest from the mean', first_ + i_, t['without the harvest farthest from the mean']['harvest left out'], tol=0.5)
                ends32(land, z[:i_] + z[i_ + 1:], t['without the harvest farthest from the mean'], f'gamma {g}, {lab} without it'); one_ = [(sum(z) - v) / (len(z) - 1) for v in z]
                for q_, v in ((0, min(one_)), (1, max(one_))): chk(f'v1.32 {land}, gamma {g}, {lab}: {"lowest" if q_ == 0 else "highest"} mean without one harvest', v, J32['gamma'][str(g)]['utility'][lab]['without one harvest'][q_], tol=1e-4)
                if land == 'U.S.':
                    ends32(land, z[:21], t['1984 to 2004'], f'gamma {g}, {lab}, 1984 to 2004'); ends32(land, z[21:], t['2005 to 2025'], f'gamma {g}, {lab}, 2005 to 2025')
                    for c_ in CR_: ends32(land, yearly_us({k: 100 * (u30(D[(a_, g)][k][1], g) - u30(D[(b_, g)][k][1], g)) for k in keys29 if k[0] == c_}, (c_,)), t[c_], f'gamma {g}, {lab}, {c_}')
    x = yr({k: 100 * (u30(D[('recal', 4)][k][1], 4) - u30(D[('recal', 2)][k][1], 4)) for k in D[('recal', 4)]}); o = J32['advice of gamma 4 minus advice of gamma 2, valued at 4']; i_ = max(range(len(x)), key=lambda q_: abs(x[q_] - mv(x))); ends32(land, x, o, 'advice of gamma 4 minus advice of gamma 2, valued at 4')
    chk(f'v1.32 {land}, the same: harvest farthest from the mean', (2013 if land == 'Pakistan' else 1984) + i_, o['without the harvest farthest from the mean']['harvest left out'], tol=0.5); ends32(land, x[:i_] + x[i_ + 1:], o['without the harvest farthest from the mean'], 'the same without it')

# ---- v1.33: after a review of v1.32 (docs/analysis_spec_v1.33.md): the gain of the distribution split into diversification, the size of the risk and the shape of the distribution. The sales
# in parts are found again here, one case at a time, with a rule written here and the forecasts as the second programs read them; means, sure amounts, shares, tests and ranges with other code
J33, ND33 = {'Pakistan': N['split'], 'U.S.': N['us_split']}, st_.NormalDist(); T33 = {False: 'in the month of the sale', True: 'a month before the sale'}
Z33 = np30.array([ND33.inv_cdf((i_ + 0.5) / 100) for i_ in range(100)]); L33 = (np30.arange(100) + 0.5) / 100; SD33 = math.sqrt(float((Z33 ** 2).mean())); S33 = np30.array([ND33.inv_cdf((i_ + 0.5) / 35) for i_ in range(35)])
ONE33, TWO33 = np30.repeat(S33, 35), np30.tile(S33, 35); LEV19 = np30.linspace(0.05, 0.95, 19)
def errors33(land):                                                              # errors of the median by place, month of issue and months ahead, as defined in the specification
    if land == 'Pakistan': return {h: {(m, o): y - np30.sort(q)[9] for (m, o, h_), q in SCM.Q.items() if h_ == h and o >= SCM.month('2013-04') and (y := SCM.outcome(m, o, h)) is not None} for h in range(1, 10)}
    return {h: {(c_, u_, o): y - q[9] for c_, C in usC.items() for (u_, o, h_), q in C.Q.items() if h_ == h and o >= 12 * 1984 and (y := C.outcome(u_, o, h)) is not None} for h in range(1, 10)}
E33 = {l_: errors33(l_) for l_ in J33}; own33 = {}
for land, E in E33.items():
    own33[land] = {1: 1.0}
    for h in range(2, 10): p_ = [(E[1][k], v) for k, v in E[h].items() if k in E[1]]; own33[land][h] = st_.correlation([a for a, _ in p_], [b for _, b in p_]); chk(f'v1.33 {land}, correlation of the errors one month and {h} months ahead', own33[land][h], J33[land]['correlations of the forecast errors, one month and h months ahead'][str(h)], tol=1e-5)
    v_ = {h: (st_.pvariance(E[h].values()) if land == 'Pakistan' else mv([st_.variance([x for k, x in E[h].items() if k[0] == c_]) for c_ in CR_])) for h in range(1, 9)}; b_ = sum(h * v for h, v in v_.items()) / sum(h * h for h in v_); m_ = mv(list(v_.values()))
    chk(f'v1.33 {land}, risk as interest: points a year for one unit of gamma', 0.5 * 12 * 100 * b_, J33[land]['risk as interest']['points of yearly interest'], tol=1e-4); chk(f'v1.33 {land}, risk as interest: R2', 1 - sum((v - b_ * h) ** 2 for h, v in v_.items()) / sum((v - m_) ** 2 for v in v_.values()), J33[land]['risk as interest']['R2'], tol=1e-4)
def pairs33(c):                                                                  # standard normal numbers and their levels: first month, then a month h months ahead that moves with it (correlation c)
    z = np30.minimum(np30.maximum(c * ONE33 + math.sqrt(max(0.0, 1 - c * c)) * TWO33, -Z33[-1]), Z33[-1]); return z, np30.array([ND33.cdf(float(x)) for x in z])
LINK33 = {('walk', h): pairs33(1 / math.sqrt(h)) for h in range(1, 10)}; LINK33 |= {('one', h): pairs33(1.0) for h in range(1, 10)}; LINK33 |= {(l_, h): pairs33(c) for l_, d in own33.items() for h, c in d.items()}
memo33 = {}
def z33(land, key, way, o, h, z, p_):                                             # log price change h months after o at the normal numbers z with the levels p_
    if isinstance(way, tuple): a_, b_ = size33(land, key, o, h); return a_ + (typical33(land, key, o, h) if way[0] == 'typical size' else way[1] * b_) * z
    k_ = (land, key[:-1], way, o, h)
    if k_ not in memo33:
        q, f, sp, er = (np30.sort(SCM.Q[(key[0], o, h)]), SCM.factor[(key[0], o, h)], SCM.spread, ePK) if land == 'Pakistan' else (np30.sort(usC[key[0]].Q[(key[1], o, h)]), usC[key[0]].factor[(key[1], o, h)], usC[key[0]].spread, eUS[key[0]])
        if way == 'size': discount30(er, o, h, 1); memo33[k_] = (q[9], math.sqrt(var30[(id(er), o, h)]))
        elif way == 'own size': memo33[k_] = (q[9], float(np30.std(at33(q[9] + f * (q - q[9]), L33))) / SD33)
        else: memo33[k_] = q if way == 'raw' else q[9] + f * (q - q[9]) if way == 'recal' else q[9] + sp(o, h, 36 if way == 'pr36' else None)
    v = memo33[k_]; return v[0] + v[1] * z if way in ('size', 'own size') else at33(v, p_)
def size33(land, key, o, h): z33(land, key, 'own size', o, h, 0.0, None); return memo33[(land, key[:-1], 'own size', o, h)]                      # median and standard deviation of the normal distribution of the same size
typ33 = {}
def typical33(land, key, o, h):                                                   # a size that does not follow the forecasts: root of the mean variance of the earlier harvests of the same crop, the same number of months after the harvest (first harvest: its own mean)
    m_ = o - case33(land, key)[0]; k_ = (land, key[:-2], key[-1], m_, h)
    if k_ not in typ33:
        same_ = [x for x in (cells if land == 'Pakistan' else keys29) if x[:-2] == key[:-2]]; old_ = [x for x in same_ if x[-1] < key[-1]] or [x for x in same_ if x[-1] == key[-1]]; typ33[k_] = math.sqrt(mv([size33(land, x, case33(land, x)[0] + m_, h)[1] ** 2 for x in old_]))
    return typ33[k_]
def at33(q, p_): return np30.where(p_ < 0.05, q[0] - (0.05 - p_) * 20 * (q[1] - q[0]), np30.where(p_ > 0.95, q[18] + (p_ - 0.95) * 20 * (q[18] - q[17]), np30.interp(p_, LEV19, q)))
def U33(z, g):
    z = np30.maximum(z, 1e-6); return np30.log(z) if g == 1 else (1 / (z if g == 2 else z * z if g == 3 else z * z * z if g == 4 else (z * z) ** 2) - 1) / (1 - g)
def case33(land, key):
    if land == 'Pakistan': t = SCM.month(f'{key[1]}-05'); return t, SCM.policy[t] + 0.05, [SCM.price[(key[0], t + k)] / SCM.price[(key[0], t)] for k in range(9)]
    C = usC[key[0]]; t = 12 * key[2] + C.harvest[key[1]] - 1; return t, CU_.RATE[t], [C.price[(key[1], t + k)] / C.price[(key[1], t)] for k in range(9)]
def parts33(land, key, way, g, before=False, link='walk', lots=None, dear=1):      # rule P: value of the crop, number of sales, share sold in the harvest month, months in store
    t, r, R_ = case33(land, key); net = lambda x, k: (x * 0.997 ** k - dear * 0.003 * k) / (1 + r) ** (k / 12); banked, left, n_, first_, months_, gap = 0.0, 1.0, 0, 0.0, 0.0, 1.0
    for k in range(9):
        if k == 8: sell = left
        else:
            if before:
                a = np30.exp(z33(land, key, way, t + k - 1, 1, *LINK33[('walk', 1)])); far = [np30.exp(z33(land, key, way, t + k - 1, j - k + 1, *LINK33[(link, j - k + 1)])) for j in range(k + 1, 9)]
                now, wait = (a, np30.array([a * net(x / a, j) for j, x in zip(range(1, 9), far)])) if k == 0 else (net(R_[k - 1] * a, k), np30.array([net(R_[k - 1] * x, j) for j, x in zip(range(k + 1, 9), far)]))
            else: now, wait = net(R_[k], k), np30.array([net(R_[k] * np30.exp(z33(land, key, way, t + k, j - k, Z33, L33)), j) for j in range(k + 1, 9)])
            shares_ = [i_ / 10 for i_ in range(10, -1, -1)] if lots is None else [i_ / round(left * lots) for i_ in range(round(left * lots), -1, -1)]; best, take, seen = None, None, []
            for s_ in shares_:                                                        # from the largest share to the smallest; a smaller one must be better
                e = float(U33(banked + left * (s_ * now + (1 - s_) * wait), g).mean(axis=1).max()); seen.append(e)
                if best is None or e > best + 1e-12: best, take = e, s_
            sell = left * take; gap = min(gap, sorted(seen)[-1] - sorted(seen)[-2])
        if sell > 1e-9: banked += sell * net(R_[k], k); n_ += 1; months_ += sell * k; first_ += sell if k == 0 else 0.0
        left -= sell
        if left <= 1e-9: break
    return banked, n_, first_, months_, gap
FL33 = {}                                                                         # random signs and draws of whole harvests, made once for each number of harvests
def quick33(x):                                                                  # the two U.S. intervals of check_us.py with 100,000 signs and draws that are kept between the calls
    x = np30.array(x, float); n = len(x)
    if n not in FL33: g_ = np30.random.default_rng(1333 + n); FL33[n] = np30.vstack([np30.ones(n), 1.0 - 2.0 * g_.integers(0, 2, size=(99999, n))]), g_.integers(0, n, size=(100000, n))
    S_, I_ = FL33[n]; up = lambda z: float(np30.mean(S_ @ z >= z.sum() - 1e-9)); lo, hi = [x.min() - 1, x.mean()], [x.mean(), x.max() + 1]
    for _ in range(32):
        c = sum(lo) / 2; lo = [c, lo[1]] if up(x - c) <= 0.05 else [lo[0], c]; c = sum(hi) / 2; hi = [hi[0], c] if up(c - x) <= 0.05 else [c, hi[1]]
    B_ = x[I_]; m_ = B_.mean(1); sb = np30.sqrt(np30.maximum(((B_ - m_[:, None]) ** 2).sum(1) / (n - 1) / n, 0.0)); se = x.std(ddof=1) / math.sqrt(n); t_ = (m_[sb > 0] - x.mean()) / sb[sb > 0]; a_, b_ = np30.quantile(t_, (0.05, 0.95))
    return min(lo[0], x.mean() - b_ * se), max(hi[1], x.mean() - a_ * se)
def ends33(land, y, o, what, near=False, mean_only=False):                         # mean and both ends of the interval; near: one sale may follow the other side of a tie
    near = near and land == 'Pakistan'; y = [0.0 if abs(v) < 1e-9 else v for v in y]; name = f'{what[:5]} {land}, {what[6:]}' if what.startswith(('v1.34 ', 'v1.35 ')) else f'v1.33 {land}, {what}'; chk(name, mv(y), o['mean'], tol=0.01 if near else 1e-4)
    if mean_only or nothing(name, y, o, 'ci90' if land == 'Pakistan' else 'wide90', land != 'Pakistan' or len(y) == 13): return
    if land == 'Pakistan': ends, key_, tol_ = SCM.interval(y), 'ci90', 0.02 if near else 3e-3
    else: ends, key_, tol_ = quick33(y), 'wide90', 0.03 + 0.03 * max(abs(v) for v in o['wide90'])
    for i_ in (0, 1): chk(f'{name}: end {i_}', ends[i_], o[key_][i_], tol=tol_)
def money33(U, g): m = mv(U); c = sure30(m, g); return [100 * (c + (u - m) / c ** (-g)) for u in U]                # yearly mean utilities -> yearly contributions to the sure amount
PT33 = {'total': ('D', 'M'), 'diversification': ('H', 'M'), 'magnitude': ('N', 'H'), 'shape': ('D', 'N'), 'magnitude from past errors': ('Z', 'H'), 'distribution over past errors': ('D', 'Z'), 'information': ('D', 'H')}; W33 = (('D', 'recal'), ('N', 'own size'), ('Z', 'size'))
stored33 = {'Pakistan': {}, 'U.S.': {}}
with open(B + 'value_split_sales.csv', newline='') as f_:
    for r in csv_.DictReader(f_): stored33['Pakistan'].setdefault((r['before'] == '1', r['way'], int(r['gamma'])), {})[(r['place'].replace('wfp_wheat_', ''), int(r['season']))] = (float(r['V']), int(r['sales']))
with gzip_.open(UF_ + 'results/us_split_sales.csv.gz', 'rt', newline='') as f_:
    for r in csv_.DictReader(f_): stored33['U.S.'].setdefault((r['before'] == '1', r['way'], int(r['gamma'])), {})[(r['group'], r['place'], int(r['season']))] = (float(r['V']), int(r['sales']))
for land, J in J33.items():
    yr, keys_ = (yPK, cells) if land == 'Pakistan' else (yearly_us, keys29); y0 = 2013 if land == 'Pakistan' else 1984; ny = 13 if land == 'Pakistan' else 42; wt = wPK if land == 'Pakistan' else wUS; X33 = {}; L33S = L32[land]; chk(f'v1.33 {land}: cases', len(keys_), J['cases'], tol=0.5)
    for before in (False, True):
        o = J[T33[before]]; tag = 'a month before, ' if before else ''; M_ = {k: (L32[land][('median', 2)] if before else D31[land][('median', 2)])[k][1] for k in keys_}; H_ = {k: (1 + v) / 2 for k, v in M_.items()}
        for lab, w in W33:
            for g in G30: X33[(before, lab, g)] = {k: parts33(land, k, w, g, before) for k in keys_}
        far_, ties_ = 0, 0                                                             # near the best share the expected utility is flat: in one Pakistani market-season two neighboring shares differ by less than 0.000001, less than the rounding of the stored forecasts
        for lab, w in W33:
            for g in G30:
                for k, z in X33[(before, lab, g)].items():
                    v = stored33[land][(before, w, g)][k]
                    if abs(z[0] - v[0]) > 1e-6 or z[1] != v[1]:
                        if z[4] < 1e-6: ties_ += 1; X33[(before, lab, g)][k] = (*v, *z[2:])
                        else: far_ += 1
        chk(f'v1.33 {land}, {tag}sales in parts that differ between the two programs without a tie, of {15 * len(keys_):,}', far_, 0, tol=0.5); chk(f'v1.33 {land}, {tag}sales in parts on the other side of a tie', ties_, 0, tol=1.5); Y_, C_ = {}, {}
        for g in G30:
            V_ = {'M': M_, 'H': H_, **{lab: {k: z[0] for k, z in X33[(before, lab, g)].items()} for lab, _ in W33}}; q_ = o['gamma'][str(g)]; Y_[g] = {n_: yr({k: u30(v, g) for k, v in d.items()}) for n_, d in V_.items()}; C_[g] = {n_: money33(y, g) for n_, y in Y_[g].items()}; one_ = [1.0] * ny
            for lab, (a, b2) in PT33.items():
                d = [p_ - s_ for p_, s_ in zip(C_[g][a], C_[g][b2])]; ends33(land, d, q_[lab]['sure'], f'{tag}gamma {g}, {lab}: sure amount'); u_ = [100 * (p_ - s_) for p_, s_ in zip(Y_[g][a], Y_[g][b2])]; ends33(land, u_, q_[lab]['utility'], f'{tag}gamma {g}, {lab}: utility')
                i_ = max(range(ny), key=lambda x: abs(u_[x] - mv(u_))); some_ = lambda keep: [p_ - s_ for p_, s_ in zip(money33([Y_[g][a][x] for x in keep], g), money33([Y_[g][b2][x] for x in keep], g))]; z = q_[lab]['without the harvest farthest from the mean']
                chk(f'v1.33 {land}, {tag}gamma {g}, {lab}: harvest farthest from the mean', y0 + i_, z['harvest left out'], tol=0.5); ends33(land, some_([x for x in range(ny) if x != i_]), z, f'{tag}gamma {g}, {lab} without it', mean_only=g not in (2, 4))
                if land == 'U.S.':
                    ends33(land, some_(range(21)), q_[lab]['1984 to 2004'], f'{tag}gamma {g}, {lab}, 1984 to 2004', mean_only=g not in (2, 4)); ends33(land, some_(range(21, 42)), q_[lab]['2005 to 2025'], f'{tag}gamma {g}, {lab}, 2005 to 2025', mean_only=g not in (2, 4))
                    for c_ in CR_: ends33(land, [p_ - s_ for p_, s_ in zip(*(money33(yearly_us({k: u30(V_[n_][k], g) for k in keys29 if k[0] == c_}, (c_,)), g) for n_ in (a, b2)))], q_[lab]['by crop'][c_], f'{tag}gamma {g}, {lab}, {c_}', mean_only=g not in (2, 4))
            for n_ in 'MHZND': ends33(land, [x - 100 for x in C_[g][n_]], q_['over a harvest sale'][n_]['sure'], f'{tag}gamma {g}, {n_} over a harvest sale')
            level = {i_ / 20: sure30(mv(yr({k: u30(1 - i_ / 20 + i_ / 20 * v, g) for k, v in M_.items()})), g) for i_ in range(21)}; s_ = max(level, key=level.get); z = q_['best fixed share with hindsight']; chk(f'v1.33 {land}, {tag}gamma {g}: best fixed share with hindsight', s_, z['share'], tol=1e-9)
            F_ = money33(yr({k: u30(1 - s_ + s_ * v, g) for k, v in M_.items()}), g); Y_[g]['F'] = yr({k: u30(1 - s_ + s_ * v, g) for k, v in M_.items()})
            for n_ in 'DNZH': ends33(land, [p_ - x for p_, x in zip(C_[g][n_], F_)], z[f'{n_} over it']['sure'], f'{tag}gamma {g}, {n_} over the best fixed share')
            h_ = o['habits'][str(g)]
            for lab, w in W33:
                for i_, n_, f in ((1, 'sales a season', 1), (2, 'share sold in the harvest month, percent', 100), (3, 'months stored', 1)): chk(f'v1.33 {land}, {tag}gamma {g}, {lab}: {n_}', f * sum(wt[k] * z[i_] for k, z in X33[(before, lab, g)].items()), h_[w][n_], tol=5e-3 if land == 'U.S.' else 0.02 * (10 if f == 100 else 1))
            S_ = {k: (L33S if before else D31[land])[('recal', g)][k][1] for k in keys_} if not before or g in (2, 4) else None                                                # one sale with the distribution
            if S_:
                y_ = yr({k: u30(v, g) for k, v in S_.items()}); c_s = money33(y_, g)
                for n_, b2 in (('D over M', 'M'), ('D over H', 'H')): ends33(land, [p_ - x for p_, x in zip(c_s, C_[g][b2])], o['one sale'][str(g)][n_]['sure'], f'{tag}gamma {g}, one sale, {n_}')
                ends33(land, [p_ - x for p_, x in zip(C_[g]['D'], c_s)], o['one sale'][str(g)]['D in parts over D with one sale']['sure'], f'{tag}gamma {g}, in parts over one sale')
        # the test over all five values with other random signs, and the change per unit of gamma
        G_ = np30.array(list(itertools.product((1.0, -1.0), repeat=13))) if land == 'Pakistan' else np30.vstack([np30.ones(42), np30.random.default_rng(133).choice([-1.0, 1.0], size=(199999, 42))])
        for lab, (a, b2) in {**PT33, 'D over the best fixed share': ('D', 'F'), 'N over the best fixed share': ('N', 'F'), 'Z over the best fixed share': ('Z', 'F')}.items():
            Y = np30.array([[100 * (p_ - s_) for p_, s_ in zip(Y_[g][a], Y_[g][b2])] for g in G30]).T; Y[:, np30.abs(Y).max(0) < 1e-6] = 0.0; m_ = G_ @ Y / ny; v_ = ((Y ** 2).sum(0) - ny * m_ ** 2) / (ny - 1) / ny; t_ = np30.where(v_ > 1e-15, m_ / np30.sqrt(np30.maximum(v_, 1e-15)), 0.0); z = o['one test over gamma 1 to 5'][lab]
            chk(f'v1.33 {land}, {tag}one test over gamma, {lab}: p, average', float((t_.mean(1) >= t_[0].mean() - 1e-9).mean()), z['p, average'], tol=0.005); chk(f'v1.33 {land}, {tag}one test over gamma, {lab}: p, largest', float((t_.max(1) >= t_[0].max() - 1e-9).mean()), z['p, largest'], tol=0.005)
            if lab in PT33: ends33(land, [sum((g - 3) * (C_[g][a][x] - C_[g][b2][x]) for g in G30) / 10 for x in range(ny)], o['change per unit of gamma'][lab], f'{tag}change per unit of gamma, {lab}')
        for name, w in (('as issued', 'raw'), ('recent errors', 'pr36'), ('all past errors', 'pr')):
            for g in (4,) if before else G30:
                c_o = money33(yr({k: u30(parts33(land, k, w, g, before)[0], g) for k in keys_}), g); z = o['other descriptions'][name][str(g)]; ends33(land, [p_ - x for p_, x in zip(c_o, C_[g]['H'])], z['over H']['sure'], f'{tag}gamma {g}, {name} over H', near=True); ends33(land, [p_ - x for p_, x in zip(C_[g]['D'], c_o)], z['D over it']['sure'], f'{tag}gamma {g}, D over {name}', near=True)
        for g in (4,) if before else G30:                                             # a farmer who believes in another size of the risk
            z, lev_ = o['another size of the risk'][str(g)], {}
            for f in (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 'typical size'):
                if f == 0: d, first_ = M_, {k: float((L32 if before else D31)[land][('median', 2)][k][0] == 0) for k in keys_}
                else: x_ = X33[(before, 'N', g)] if f == 1 else {k: parts33(land, k, (f, 1) if f == 'typical size' else ('own size', f), g, before) for k in keys_}; d, first_ = {k: x[0] for k, x in x_.items()}, {k: x[2] for k, x in x_.items()}
                c_f, q_ = money33(yr({k: u30(v, g) for k, v in d.items()}), g), z[str(f)]; what = f'{tag}gamma {g}, size of the risk {f}'; lev_[f] = mv(c_f); chk(f'v1.33 {land}, {what}: share sold in the harvest month, percent', 100 * sum(wt[k] * v for k, v in first_.items()), q_['share sold in the harvest month, percent'], tol=5e-3 if land == 'U.S.' else 0.2)
                for n_, b2 in (('over H', C_[g]['H']), ('minus the right size', C_[g]['N']), ('over a harvest sale', [100.0] * ny)): ends33(land, [p_ - x for p_, x in zip(c_f, b2)], q_[n_] if n_ == 'over a harvest sale' else q_[n_]['sure'], f'{what}, {n_}', near=True, mean_only=g != 4)
            lev_.pop('typical size'); chk(f'v1.33 {land}, {tag}gamma {g}: the size of the risk with the largest gain', max(lev_, key=lev_.get), z['best factor'], tol=1e-9)
        for name, kw, g in ((("with the correlations of the forecast's own errors", {'link': land}, 4), ('with a correlation of one', {'link': 'one'}, 4)) if before else ((None, {'lots': 4}, 4), (None, {'lots': 4}, 5), ('storage', {'dear': 2}, 4))):
            z = J['storage cost doubled']['gamma'][str(g)] if name == 'storage' else o[name] if name else o['sales only in quarters of the crop'][str(g)]; x_ = {lab: money33(yr({k: u30(parts33(land, k, w, g, before, **kw)[0], g) for k in keys_}), g) for lab, w in W33}; x_['H'] = C_[g]['H']
            if name == 'storage':                                                     # the median's sales change with the cost
                def dear33(k): t, r, R_ = case33(land, k); net = lambda x, j: (x * 0.997 ** j - 0.006 * j) / (1 + r) ** (j / 12); med_ = lambda o_, h: math.exp((SCM.Q[(k[0], o_, h)] if land == 'Pakistan' else usC[k[0]].Q[(k[1], o_, h)])[9]); return next((net(R_[i_], i_) for i_ in range(8) if net(R_[i_], i_) >= max(net(R_[i_] * med_(t + i_, j - i_), j) for j in range(i_ + 1, 9))), net(R_[8], 8))
                m_d = {k: dear33(k) for k in keys_}; x_['M'], x_['H'] = money33(yr({k: u30(v, g) for k, v in m_d.items()}), g), money33(yr({k: u30((1 + v) / 2, g) for k, v in m_d.items()}), g)
            for lab, (a, b2) in PT33.items():
                if a in x_ and b2 in x_: ends33(land, [p_ - s_ for p_, s_ in zip(x_[a], x_[b2])], z[lab]['sure'], f'{tag}{name or "quarters"}, gamma {g}, {lab}', near=True)
        # average revenue and its swing between harvests; ranges and p-values with other draws
        for g in (2, 4):
            rev = {'M': M_, 'H': H_, **{lab: {k: z[0] for k, z in X33[(before, lab, g)].items()} for lab, _ in W33}, 'D, one sale': {k: (L33S if before else D31[land])[('recal', g)][k][1] for k in keys_}}; y_ = {n_: np30.array(yr({k: 100 * (v - 1) for k, v in d.items()})) for n_, d in rev.items()}; rng_ = np30.random.default_rng(33); pick_ = rng_.integers(0, ny, (60000, ny)); sd_ = lambda x: np30.sqrt(((x - x.mean(-1, keepdims=True)) ** 2).sum(-1) / (ny - 1))
            for n_, x in y_.items():
                z = o['average revenue and its swing'][str(g)][n_]; what = f'v1.33 {land}, {tag}gamma {g}, revenue, {n_}'; chk(f'{what}: mean', float(x.mean()), z['mean'], tol=1e-4); chk(f'{what}: standard deviation', float(sd_(x)), z['sd'], tol=1e-4); chk(f'{what}: eight worst harvests', mv(sorted(x)[:8]), z['eight worst harvests'], tol=1e-4)
                if n_ != 'M':
                    ratio = float(sd_(x) / sd_(y_['M'])); chk(f'{what}: ratio to the median', ratio, z['ratio'], tol=1e-5); ends33(land, list(x - y_['M']), z['minus the median'], f'{tag}gamma {g}, revenue, {n_} minus the median')
                    lo_, hi_ = np30.percentile(sd_(x[pick_]) / np30.maximum(sd_(y_['M'][pick_]), 1e-12), (5, 95)); chk(f'{what}: ratio, lower end', float(lo_), z['ratio90'][0], tol=0.015); chk(f'{what}: ratio, upper end', float(hi_), z['ratio90'][1], tol=0.015)
                    a0, b0 = x - x.mean(), y_['M'] - y_['M'].mean(); w_ = G_[:60000] > 0; p_ = float((sd_(np30.where(w_, a0, b0)) / sd_(np30.where(w_, b0, a0)) <= ratio + 1e-12).mean()); chk(f'{what}: p of the smaller swing', p_, z['p'], tol=0.01)
        for g in G30:                                                             # one message for everybody
            z = o['advice for gamma 4 against advice for the own gamma'][str(g)]; f4 = {'in parts': {k: x[0] for k, x in X33[(before, 'D', 4)].items()}, 'one sale': {k: (L33S if before else D31[land])[('recal', 4)][k][1] for k in keys_}}
            for n_, d in f4.items():
                c4 = money33(yr({k: u30(v, g) for k, v in d.items()}), g); ends33(land, [p_ - x for p_, x in zip(c4, C_[g]['M'])], o['advice for gamma 4 over the median'][str(g)][n_]['sure'], f'{tag}advice for gamma 4 over the median, gamma {g}, {n_}')
                if n_ == 'in parts' or not before or g in (2, 4): own_ = C_[g]['D'] if n_ == 'in parts' else money33(yr({k: u30((L33S if before else D31[land])[('recal', g)][k][1], g) for k in keys_}), g); ends33(land, [p_ - x for p_, x in zip(c4, own_)], z[n_]['sure'], f'{tag}advice for gamma 4 against the own, gamma {g}, {n_}')
    # what the distribution promises when it first disagrees with the median, and what followed
    for g in G30:
        P_ = {}
        for k_ in keys_:
            t, r, R_ = case33(land, k_); net = SCM.net if land == 'Pakistan' else CU_.net; P_[k_] = 0.0
            for k in range(8):
                now = float(net(R_[k], k, r)); med_ = [float(net(R_[k] * math.exp(z33(land, k_, 'raw', t + k, j - k, Z33, np30.array([0.5]))[0]), j, r)) for j in range(k + 1, 9)]; eu = [float(U33(net(R_[k] * np30.exp(z33(land, k_, 'recal', t + k, j - k, Z33, L33)), j, r), g).mean()) for j in range(k + 1, 9)]; m_sells, d_sells = now >= max(med_), u30(now, g) >= max(eu)
                if m_sells != d_sells: P_[k_] = u30(now, g) - eu[med_.index(max(med_))] if d_sells else max(eu) - u30(now, g)
                if m_sells or d_sells: break
        z = J['promise and delivery'][str(g)]; a = yr({k: 100 * v for k, v in P_.items()}); b2 = yr({k: 100 * (u30(D31[land][('recal', g)][k][1], g) - u30(D31[land][('median', g)][k][1], g)) for k in keys_}); ends33(land, a, z['promised'], f'gamma {g}, promised'); ends33(land, b2, z['delivered'], f'gamma {g}, delivered'); ends33(land, [q_ - p_ for p_, q_ in zip(a, b2)], z['difference'], f'gamma {g}, delivered minus promised')
    if land == 'U.S.':
        d = {k: 100 * (u30(X33[(False, 'D', 4)][k][0], 4) - u30((1 + D31[land][('median', 2)][k][1]) / 2, 4)) for k in keys29}; y_ = {c_: yearly_us({k: v for k, v in d.items() if k[0] == c_}, (c_,)) for c_ in CR_}
        for a, b2 in (('wheat', 'corn'), ('wheat', 'soybeans'), ('corn', 'soybeans')): chk(f'v1.33 U.S., information, correlation between {a} and {b2}', st_.correlation(y_[a], y_[b2]), J['correlation of the yearly information between crops, gamma 4'][f'{a} and {b2}'], tol=1e-5)

# ---- v1.34: after two reviews of v1.33 (docs/analysis_spec_v1.34.md): the split in both orders, right and wrong sizes of the risk compared directly, the size of today against the usual size. The
# farmers O (size known, one sale) and Y (usual size) are found again here, one case at a time, with the rule written above (parts33); so are the farmers with wrong sizes
J34, PR34 = {'Pakistan': N['orders'], 'U.S.': N['us_orders']}, {'half at harvest over the median': ('H', 'M'), 'then the size and the share': ('N', 'H'), 'the size, one sale, over the median': ('O', 'M'), 'then the share': ('N', 'O'),
    'the size, one sale, over half at harvest': ('O', 'H'), 'the size over the median': ('N', 'M'), 'shape': ('D', 'N'), 'size of today over the usual size': ('N', 'Y'), 'usual size over half at harvest': ('Y', 'H'), 'one sale: distribution over the size': ('D1', 'O')}
stored34 = {'Pakistan': {}, 'U.S.': {}}
with open(B + 'split_orders_sales.csv', newline='') as f_:
    for r in csv_.DictReader(f_): stored34['Pakistan'].setdefault((r['before'] == '1', r['farmer'], int(r['gamma'])), {})[(r['place'].replace('wfp_wheat_', ''), int(r['season']))] = float(r['V'])
with gzip_.open(UF_ + 'results/us_orders_sales.csv.gz', 'rt', newline='') as f_:
    for r in csv_.DictReader(f_): stored34['U.S.'].setdefault((r['before'] == '1', r['farmer'], int(r['gamma'])), {})[(r['group'], r['place'], int(r['season']))] = float(r['V'])
def redraw34(a_, b_, g):                                                          # percentile interval with both sure amounts computed again in every sample of whole harvests, other draws
    a_, b_ = np30.array(a_), np30.array(b_); i_ = np30.random.default_rng(1734).integers(0, len(a_), (60000, len(a_))); inv_ = lambda m: (1 + (1 - g) * m) ** (1 / (1 - g)); d = 100 * (inv_(a_[i_].mean(1)) - inv_(b_[i_].mean(1))); return [float(x) for x in np30.percentile(d, (5, 95))]
for land, J in J34.items():
    yr, keys_ = (yPK, cells) if land == 'Pakistan' else (yearly_us, keys29); ny = 13 if land == 'Pakistan' else 42; y0 = 2013 if land == 'Pakistan' else 1984; chk(f'v1.34 {land}: cases', len(keys_), J['cases'], tol=0.5); chk(f'v1.34 {land}: harvests', ny, J['harvests'], tol=0.5)
    G_ = np30.array(list(itertools.product((1.0, -1.0), repeat=13))) if land == 'Pakistan' else np30.vstack([np30.ones(42), np30.random.default_rng(134).choice([-1.0, 1.0], size=(199999, 42))])
    def joint34(D):
        D = np30.array(D, float).T; D[:, np30.abs(D).max(0) < 1e-6] = 0.0; m_ = G_ @ D / ny; v_ = ((D ** 2).sum(0) - ny * m_ ** 2) / (ny - 1) / ny; t_ = np30.where(v_ > 1e-15, m_ / np30.sqrt(np30.maximum(v_, 1e-15)), 0.0); return float((t_.mean(1) >= t_[0].mean() - 1e-9).mean()), float((t_.max(1) >= t_[0].max() - 1e-9).mean())
    for before in (False, True):
        o = J[T33[before]]; tag = 'a month before, ' if before else ''; far_, ties_, Y_, C_ = 0, 0, {}, {}
        for g in G30:
            M_ = {k: (L32[land][('median', 2)] if before else D31[land][('median', 2)])[k][1] for k in keys_}; V_ = {'M': M_, 'H': {k: (1 + v) / 2 for k, v in M_.items()}}
            for n_, w, lots in (('O', 'own size', 1), ('N', 'own size', None), ('Y', ('typical size', 1), None)):
                V_[n_] = {}
                for k in keys_:
                    z = parts33(land, k, w, g, before, lots=lots); v = stored34[land][(before, n_, g)][k]
                    if abs(z[0] - v) > 1e-6:
                        if z[4] < 1e-6: ties_ += 1
                        else: far_ += 1
                    V_[n_][k] = v if z[4] < 1e-6 else z[0]
            V_['D'] = {k: stored33[land][(before, 'recal', g)][k][0] for k in keys_}
            if not before or g in (2, 4): V_['D1'] = {k: (L32 if before else D31)[land][('recal', g)][k][1] for k in keys_}
            Y_[g] = {n_: yr({k: u30(v, g) for k, v in d.items()}) for n_, d in V_.items()}; C_[g] = {n_: money33(y, g) for n_, y in Y_[g].items()}
            for lab, (a, b2) in PR34.items():
                if a not in C_[g]: continue
                q_ = o['gamma'][str(g)][lab]; ends33(land, [p_ - s_ for p_, s_ in zip(C_[g][a], C_[g][b2])], q_['sure'], f'v1.34 {tag}gamma {g}, {lab}: sure amount', mean_only=g not in (2, 4)); ends33(land, [100 * (p_ - s_) for p_, s_ in zip(Y_[g][a], Y_[g][b2])], q_['utility'], f'v1.34 {tag}gamma {g}, {lab}: utility', mean_only=g not in (2, 4))
                if land == 'U.S.':
                    keep = [x for x in range(ny) if y0 + x != 2008]; ends33(land, [p_ - s_ for p_, s_ in zip(money33([Y_[g][a][x] for x in keep], g), money33([Y_[g][b2][x] for x in keep], g))], q_['without 2008'], f'v1.34 {tag}gamma {g}, {lab}, without 2008', mean_only=g != 4)
        chk(f'v1.34 {land}, {tag}sales of the farmers O, N and Y that differ between the two programs without a tie, of {15 * len(keys_):,}', far_, 0, tol=0.5); chk(f'v1.34 {land}, {tag}the same on the other side of a tie', ties_, 0, tol=2.5)
        for lab, (a, b2) in PR34.items():
            if all(a in C_[g] for g in G30):
                p1, p2 = joint34([[100 * (p_ - s_) for p_, s_ in zip(Y_[g][a], Y_[g][b2])] for g in G30]); z = o['one test over gamma 1 to 5'][lab]; chk(f'v1.34 {land}, {tag}one test over gamma, {lab}: p, average', p1, z['p, average'], tol=0.005); chk(f'v1.34 {land}, {tag}one test over gamma, {lab}: p, largest', p2, z['p, largest'], tol=0.005)
                ends33(land, [sum((g - 3) * (C_[g][a][x] - C_[g][b2][x]) for g in G30) / 10 for x in range(ny)], o['change per unit of gamma'][lab], f'v1.34 {tag}change per unit of gamma, {lab}')
            z = o['sure amounts computed again in every sample, gamma 4'][lab]; e_ = redraw34(Y_[4][a], Y_[4][b2], 4); chk(f'v1.34 {land}, {tag}{lab}: mean, computed again', mv(C_[4][a]) - mv(C_[4][b2]), z['mean'], tol=1e-4)
            for i_ in (0, 1): chk(f'v1.34 {land}, {tag}{lab}: end {i_}, computed again', e_[i_], z['ci90'][i_], tol=0.03 + 0.03 * max(abs(v) for v in z['ci90']))
        for f, q_ in o['right size minus a wrong size'].items():
            W_ = {g: yr({k: u30(parts33(land, k, ('own size', float(f)), g, before)[0], g) for k in keys_}) for g in ((4,) if before else G30)}
            for g, w_ in W_.items():
                cw = money33(w_, g); ends33(land, [p_ - s_ for p_, s_ in zip(C_[g]['N'], cw)], q_[str(g)]['sure'], f'v1.34 {tag}gamma {g}, right size minus {f}: sure amount', near=True, mean_only=g != 4); ends33(land, [100 * (p_ - s_) for p_, s_ in zip(Y_[g]['N'], w_)], q_[str(g)]['utility'], f'v1.34 {tag}gamma {g}, right size minus {f}: utility', near=True, mean_only=g != 4)
                if land == 'U.S.': keep = [x for x in range(ny) if y0 + x != 2008]; ends33(land, [p_ - s_ for p_, s_ in zip(money33([Y_[g]['N'][x] for x in keep], g), money33([w_[x] for x in keep], g))], q_[str(g)]['without 2008'], f'v1.34 {tag}gamma {g}, right size minus {f}, without 2008', mean_only=g != 4)
            if not before: p1, p2 = joint34([[100 * (p_ - s_) for p_, s_ in zip(Y_[g]['N'], W_[g])] for g in (2, 3, 4, 5)]); z = q_['one test over gamma 2 to 5']; chk(f'v1.34 {land}, one test over gamma 2 to 5, right size minus {f}: p, average', p1, z['p, average'], tol=0.01); chk(f'v1.34 {land}, one test over gamma 2 to 5, right size minus {f}: p, largest', p2, z['p, largest'], tol=0.02)      # a single sale on the other side of a tie (Pakistan, gamma 5, 1.5 times the size) moves this p-value by 0.013
            z = q_['sure amounts computed again in every sample, gamma 4']; e_ = redraw34(Y_[4]['N'], W_[4], 4)
            for i_ in (0, 1): chk(f'v1.34 {land}, {tag}right size minus {f}: end {i_}, computed again', e_[i_], z['ci90'][i_], tol=0.03 + 0.03 * max(abs(v) for v in z['ci90']))
# the usual size as a review defined it, for each state and waiting time: X from the forecasts issued in 1981 to 1983, W from the forecasts of the same calendar month in all earlier years since 1981
R34 = J34['U.S.']['the usual size as a review defined it, in the month of the sale']; var34 = {}
for c_, C in usC.items():
    for (u_, o_, h), q in C.Q.items(): q = np30.sort(q); var34.setdefault((c_, u_, h), {})[o_] = (float(np30.std(at33(q[9] + C.factor[(u_, o_, h)] * (q - q[9]), L33))) / SD33) ** 2
def usual34(which, key, o_, h): v = var34[(key[0], key[1], h)]; return math.sqrt(mv([x for t, x in v.items() if 12 * 1981 <= t < 12 * 1984] if which == 'X' else [x for t, x in v.items() if t < o_ and (o_ - t) % 12 == 0]))
def parts34(which, key, g):                                                        # rule P once more, with a standard deviation from usual34
    t, r, R_ = case33('U.S.', key); net = lambda x, k: (x * 0.997 ** k - 0.003 * k) / (1 + r) ** (k / 12); banked, left = 0.0, 1.0
    for k in range(8):
        wait = np30.array([net(R_[k] * np30.exp(size33('U.S.', key, t + k, j - k)[0] + usual34(which, key, t + k, j - k) * Z33), j) for j in range(k + 1, 9)]); best, take = None, None
        for i_ in range(10, -1, -1):
            e = float(U33(banked + left * (i_ / 10 * net(R_[k], k) + (1 - i_ / 10) * wait), g).mean(axis=1).max())
            if best is None or e > best + 1e-12: best, take = e, i_ / 10
        banked += left * take * net(R_[k], k); left *= 1 - take
        if left <= 1e-9: return banked
    return banked + left * net(R_[8], 8)
for g in (4,):
    y_ = {n_: yearly_us({k: u30(parts34(n_, k, g), g) for k in keys29}) for n_ in 'XW'}; m_ = {k: D31['U.S.'][('median', 2)][k][1] for k in keys29}; y_['H'] = yearly_us({k: u30((1 + v) / 2, g) for k, v in m_.items()}); y_['N'] = yearly_us({k: u30(stored34['U.S.'][(False, 'N', g)][k], g) for k in keys29}); c4 = {n_: money33(y, g) for n_, y in y_.items()}
    for a, b2 in (('X', 'H'), ('N', 'X'), ('W', 'H'), ('N', 'W')):
        q_ = R34[str(g)][f'{a} - {b2}']; ends33('U.S.', [p_ - s_ for p_, s_ in zip(c4[a], c4[b2])], q_['sure'], f'v1.34 usual size of the review, gamma {g}, {a} - {b2}'); keep = [x for x in range(42) if x != 24]
        ends33('U.S.', [p_ - s_ for p_, s_ in zip(money33([y_[a][x] for x in keep], g), money33([y_[b2][x] for x in keep], g))], q_['without 2008'], f'v1.34 usual size of the review, gamma {g}, {a} - {b2}, without 2008')
    for n_ in 'XW': chk(f'v1.34 U.S., gamma 4, {n_} over a sale at harvest', mv(c4[n_]) - 100, J34['U.S.']['sure amounts over a sale at harvest, gamma 4'][n_], tol=1e-4)

# ---- v1.34: results/orders_extra.json from the stored sales alone: the farmers against a sale at harvest, their average revenue, the size of the forecast against that of past errors; and how lopsided the distributions are
X34 = json.load(open(B + 'orders_extra.json'))
for land, name_ in (('Pakistan', 'Pakistan'), ('U.S.', 'United States')):
    yr, keys_ = (yPK, cells) if land == 'Pakistan' else (yearly_us, keys29)
    for before in (False, True):
        for g in G30:
            q_ = X34[name_][T33[before]][str(g)]; M_ = {k: (L32[land][('median', 2)] if before else D31[land][('median', 2)])[k][1] for k in keys_}; V_ = {n_: {k: stored34[land][(before, n_, g)][k] for k in keys_} for n_ in 'ONY'}; V_['Z'] = {k: stored33[land][(before, 'size', g)][k][0] for k in keys_}; V_['M'] = M_; V_['H'] = {k: (1 + v) / 2 for k, v in M_.items()}
            C_ = {n_: money33(yr({k: u30(v, g) for k, v in d.items()}), g) for n_, d in V_.items()}; tag = f"v1.34 {'a month before, ' if before else ''}gamma {g}, "
            for n_ in 'OYN': ends33(land, [x - 100 for x in C_[n_]], q_['over a sale at harvest'][n_], tag + f'{n_} over a sale at harvest', mean_only=g != 4)
            ends33(land, [a - b_ for a, b_ in zip(C_['N'], C_['Z'])], q_['the size of the forecast over the size of past errors, sales in parts'], tag + 'N - Z', mean_only=g != 4); ends33(land, [a - b_ for a, b_ in zip(C_['O'], C_['Z'])], q_['the size, one sale, over the size of past errors in parts'], tag + 'O - Z', mean_only=g != 4)
            if g == 4:                                                             # average revenue over a sale at harvest and its swing between the harvests
                R_34 = {n_: [100 * (x - 1) for x in yr(d)] for n_, d in V_.items()}; sd34 = lambda y: math.sqrt(sum((v - mv(y)) ** 2 for v in y) / (len(y) - 1)); i_34 = np30.random.default_rng(2034).integers(0, len(R_34['M']), (60000, len(R_34['M'])))
                for n_, y in R_34.items():
                    z = q_['average revenue and its swing'][n_]; chk(f'v1.34 {land}, {tag}{n_}: average revenue', mv(y), z['mean'], tol=1e-5); chk(f'v1.34 {land}, {tag}{n_}: its swing', sd34(y), z['sd'], tol=1e-5); chk(f'v1.34 {land}, {tag}{n_}: eight worst harvests', mv(sorted(y)[:8]), z['eight worst harvests'], tol=1e-5)
                    if n_ != 'M':
                        ends33(land, [a - b_ for a, b_ in zip(y, R_34['M'])], z['minus the median'], tag + f'average revenue, {n_} - M'); chk(f'v1.34 {land}, {tag}{n_}: swing by that of the median', sd34(y) / sd34(R_34['M']), z['ratio'], tol=1e-6); x_ = np30.percentile(np30.array(y)[i_34].std(axis=1, ddof=1) / np30.array(R_34['M'])[i_34].std(axis=1, ddof=1), (5, 95))
                        for i_ in (0, 1): chk(f'v1.34 {land}, {tag}{n_}: the same, end {i_}', float(x_[i_]), z['ratio90'][i_], tol=0.02)
for land, name_ in (('Pakistan', 'Pakistan'), ('U.S.', 'United States')):         # how lopsided the distributions are, for every case and pair of months, with the weights of the main comparisons
    keys_ = cells if land == 'Pakistan' else keys29; num_, a_, b_ = {}, [], []
    for key in keys_: x = (key[:-2], key[-1]); num_[x] = num_.get(x, 0) + 1
    ng_ = len({x for x, _ in num_}) * len({y for _, y in num_})
    for key in keys_:
        t = case33(land, key)[0]
        for k in range(8):
            for j in range(k + 1, 9):
                q = np30.sort(SCM.Q[(key[0], t + k, j - k)]) if land == 'Pakistan' else np30.sort(usC[key[0]].Q[(key[1], t + k, j - k)]); w = 1 / (ng_ * num_[(key[:-2], key[-1])] * 36); z = at33(q, L33); a_.append((float(((q[18] - q[9]) - (q[9] - q[0])) / (q[18] - q[0])), w)); b_.append((float((mv(z) - q[9]) / (np30.std(z) / SD33)), w))
    for lab, v in (('upper minus lower half of the interval, divided by its width', a_), ('mean minus median, divided by the standard deviation', b_)):
        v.sort(); q_ = X34['how lopsided the recalibrated distributions are'][name_][lab]; c, got = 0.0, {}
        for x, w in v:
            c += w
            for p_ in (0.1, 0.5, 0.9):
                if p_ not in got and c >= p_ - 1e-9: got[p_] = x
        chk(f'v1.34 {land}, {lab}: weights', c, 1.0, tol=1e-9); chk(f'v1.34 {land}, {lab}: median', got[0.5], q_['median'], tol=1e-4)
        for i_, p_ in enumerate((0.1, 0.9)): chk(f'v1.34 {land}, {lab}: percentile {p_}', got[p_], q_['tenth and ninetieth percentile'][i_], tol=1e-4)
        chk(f'v1.34 {land}, {lab}: within 0.1 of zero', 100 * sum(w for x, w in v if abs(x) <= 0.1), q_['share within 0.1 of zero, percent'], tol=0.01)

# ---- v1.35: after two reviews of v1.34 (docs/analysis_spec_v1.35.md): every version of the advice against half at harvest at both times of decision, with and without the harvest of 2008; one sale by the size
# of the risk against the whole distribution; and what was special about 2008. The sales are the stored ones, which were found again above; the discount is found again here with the rules of v1.30 and v1.32
J35, C35, stored35 = N['versions'], {}, {'Pakistan': {}, 'U.S.': {}}
with gzip_.open(B + 'discount_sales.csv.gz', 'rt', newline='') as f_:
    for r in csv_.DictReader(f_): land = 'Pakistan' if r['land'] == 'Pakistan' else 'U.S.'; stored35[land].setdefault((r['before'] == '1', int(r['gamma'])), {})[(r['place'].replace('wfp_wheat_', ''), int(r['season'])) if land == 'Pakistan' else (r['group'], r['place'], int(r['season']))] = float(r['V'])
for land, name_ in (('Pakistan', 'Pakistan'), ('U.S.', 'United States')):
    yr, keys_ = (yPK, cells) if land == 'Pakistan' else (yearly_us, keys29); ny = 13 if land == 'Pakistan' else 42; y0 = 2013 if land == 'Pakistan' else 1984; keep = [x for x in range(ny) if y0 + x != 2008]; i_08 = 2008 - y0
    G_ = np30.array(list(itertools.product((1.0, -1.0), repeat=13))) if land == 'Pakistan' else np30.vstack([np30.ones(42), np30.random.default_rng(135).choice([-1.0, 1.0], size=(199999, 42))])
    def joint35(D):
        D = np30.array(D, float).T; D[:, np30.abs(D).max(0) < 1e-6] = 0.0; m_ = G_ @ D / ny; v_ = ((D ** 2).sum(0) - ny * m_ ** 2) / (ny - 1) / ny; t_ = np30.where(v_ > 1e-15, m_ / np30.sqrt(np30.maximum(v_, 1e-15)), 0.0); return float((t_.mean(1) >= t_[0].mean() - 1e-9).mean()), float((t_.max(1) >= t_[0].max() - 1e-9).mean())
    for before in (False, True):
        q_, tag, Y_ = J35[name_][T33[before]], 'a month before, ' if before else '', {}
        for g in G30:
            M_ = {k: (L32[land][('median', 2)] if before else D31[land][('median', 2)])[k][1] for k in keys_}; V_ = {n_: {k: stored34[land][(before, n_, g)][k] for k in keys_} for n_ in 'ONY'}; V_ |= {n_: {k: stored33[land][(before, w, g)][k][0] for k in keys_} for n_, w in (('Z', 'size'), ('D', 'recal'))}
            V_['M'], V_['H'] = M_, {k: (1 + v) / 2 for k, v in M_.items()}; V_['S'] = M_ if g == 1 else {k: (pk32('one number', *k, g) if land == 'Pakistan' else us32('one number', k, g))[1] for k in keys_} if before else {k: D31[land][('one number', g)][k][1] for k in keys_}
            chk(f'v1.35 {land}, {tag}gamma {g}: sales by the discount that differ between the two programs, of {len(keys_):,}', sum(abs(V_['S'][k] - stored35[land][(before, g)][k]) > 1e-6 for k in keys_), 0, tol=0.5)
            if g == 4: V_['D1'] = {k: (L32 if before else D31)[land][('recal', 4)][k][1] for k in keys_}
            Y_[g] = {n_: yr({k: u30(v, g) for k, v in d.items()}) for n_, d in V_.items()}; C_ = {n_: money33(y, g) for n_, y in Y_[g].items()}
            for a, b2, o, what in [(n_, 'H', q_['over half at harvest'][n_][str(g)], f'{n_} over half at harvest') for n_ in 'NDOZSY'] + [('O', 'D', q_['one sale by the size against the whole distribution, O - D'][str(g)], 'O - D')]:
                d_ = [x - z for x, z in zip(C_[a], C_[b2])]; e_ = [100 * (x - z) for x, z in zip(Y_[g][a], Y_[g][b2])]; name = f'{tag}gamma {g}, {what}'; ends33(land, d_, o['all harvests'], 'v1.35 ' + name, mean_only=g not in (2, 4)); one_ = [(sum(d_) - v) / (ny - 1) for v in d_]
                for i_, f in enumerate((lambda v: v > 1e-5, lambda v: v < -1e-5, lambda v: abs(v) <= 1e-5)): chk(f'v1.35 {land}, {name}: harvests {("ahead", "behind", "equal")[i_]}', sum(map(f, e_)), o['harvests ahead, behind, equal, by mean utility'][i_], tol=0.5)
                for i_, v in enumerate((min(one_), max(one_))): chk(f'v1.35 {land}, {name}: {("lowest", "highest")[i_]} mean without one harvest', v, o['all harvests']['without one harvest'][i_], tol=1e-4)
                if land == 'U.S.': ends33(land, [x - z for x, z in zip(money33([Y_[g][a][x] for x in keep], g), money33([Y_[g][b2][x] for x in keep], g))], o['without 2008'], 'v1.35 ' + name + ', without 2008', mean_only=g != 4); chk(f'v1.35 {land}, {name}: 2008 alone', d_[i_08], o['2008 alone'], tol=1e-4)
            if g == 4:
                s1 = [x - z for x, z in zip(C_['D1'], C_['O'])]; ends33(land, s1, q_['shape with one sale, gamma 4'], 'v1.35 ' + tag + 'shape with one sale'); ends33(land, [x - z - v for x, z, v in zip(C_['D'], C_['N'], s1)], q_['shape in parts minus shape with one sale, gamma 4'], 'v1.35 ' + tag + 'shape in parts minus shape with one sale'); C35[land, before] = C_
        for n_ in 'NDOZSY':
            p1, p2 = joint35([[100 * (x - z) for x, z in zip(Y_[g][n_], Y_[g]['H'])] for g in G30]); z = q_['one test over gamma 1 to 5'][n_]; chk(f'v1.35 {land}, {tag}{n_} over half at harvest, one test over gamma, average', p1, z['p, average'], tol=0.012); chk(f'v1.35 {land}, {tag}{n_} over half at harvest, one test over gamma, largest', p2, z['p, largest'], tol=0.012)
S35, big35 = J35['United States']['what was special about 2008'], {}
for y in range(1984, 2026):                                                        # the size of the risk at harvest, four months ahead: the forecast's own, and the usual one of the earlier harvests; states first, then crops
    a_, b_ = [], []
    for c_ in CR_:
        k_ = [k for k in keys29 if k[0] == c_ and k[2] == y]; t = [case33('U.S.', k)[0] for k in k_]; a_.append(mv([size33('U.S.', k, x, 4)[1] for k, x in zip(k_, t)])); b_.append(mv([typical33('U.S.', k, x, 4) for k, x in zip(k_, t)]))
    big35[y] = mv(a_) / mv(b_); chk(f'v1.35 U.S., size of the forecast over the usual size, harvest of {y}', big35[y], S35['size of the forecast over the usual size, at harvest for four months ahead'][str(y)], tol=1e-4)
top35 = sorted(big35, key=big35.get, reverse=True)[:10]; chk('v1.35 U.S., the ten harvests with the highest ratio are the same', len(set(top35) & set(S35['harvests with the highest ratio'])), 10, tol=0.5)
for before in (False, True):
    C_, z = C35['U.S.', before], S35[f'lead over the usual size in the others of these harvests, {T33[before]}']; o_ = [y for y in top35 if y != 2008]; chk(f"v1.35 U.S., {'a month before, ' if before else ''}N - Y in the others of these harvests", mv([C_['N'][y - 1984] - C_['Y'][y - 1984] for y in o_]), z['mean'], tol=1e-4); chk('v1.35 U.S., number of these harvests', len(o_), z['harvests'], tol=0.5)
w_08 = [case33('U.S.', k)[2] for k in keys29 if k[0] == 'wheat' and k[2] == 2008]; chk('v1.35 U.S. wheat, harvest of 2008: states', len(w_08), S35['states'], tol=0.5)
for i_ in range(9): chk(f'v1.35 U.S. wheat, harvest of 2008: price after {i_} months, harvest month = 100', 100 * mv([x[i_] for x in w_08]), S35['wheat, harvest of 2008: average price, harvest month = 100'][i_], tol=1e-4)

# ---- v1.36: the second registered U.S. test (external_us2/PROTOCOL.md, https://osf.io/4tmd9): the two steps, the six other tests, the three comparisons without a test, the harvest of 2008, single crops,
# periods and the first crops next to the new ones, computed again from the sales that are stored for relative risk aversion 4. The sales themselves were found again from the forecasts and the prices by
# external_us2/check2.py, a program that was written before the prices were opened
T36, DIR36 = N['second'], B + '../external_us2/'; J36, D36 = T36['registered'], T36['described']; pick36 = lambda o, s_: next(v for k, v in o.items() if k.startswith(s_)); short36 = lambda o, s_: next(k for k in o if k.startswith(s_))
with gzip_.open(DIR36 + 'results/second_test_sales.csv.gz', 'rt', newline='') as f_: rows36 = [{**r, 'season': int(r['season'])} for r in csv_.DictReader(f_)]
with open(DIR36 + 'first_years.csv', newline='') as f_: old36 = {int(r['harvest']): {k: float(v) for k, v in r.items() if k != 'harvest'} for r in csv_.DictReader(f_)}
CR36, Y36 = sorted({r['group'] for r in rows36}), sorted({r['season'] for r in rows36}); chk('v1.36 second test: state-seasons', len(rows36), T36['state-seasons'], tol=0.5); chk('v1.36 second test: harvests', len(Y36), T36['harvests'], tol=0.5); chk('v1.36 second test: harvests from 1984 to 2025', sum(1984 <= y <= 2025 for y in Y36), 42, tol=0.5)
for c_ in CR36: chk(f'v1.36 {c_}: states', len({r['place'] for r in rows36 if r['group'] == c_}), T36['crops'][c_]['states'], tol=0.5); chk(f'v1.36 {c_}: state-seasons', sum(r['group'] == c_ for r in rows36), T36['crops'][c_]['state_seasons'], tol=0.5); chk(f'v1.36 {c_}: states that meet the rule', sum(v['used'] for k, v in T36['panel'].items() if k.startswith(c_ + '|')), T36['crops'][c_]['states'], tol=0.5)
chk('v1.36: state-seasons used and left out are all states times 42 harvests', len(rows36) + len(T36['left out']), 42 * sum(o['states'] for o in T36['crops'].values()), tol=0.5)
def sure36(w, before=False, keep=None):                                             # yearly contributions to the sure amount of the farmer w: mean utility of the states of a crop, then of the crops
    cell = defaultdict(lambda: defaultdict(list)); name = f'V {w}' + (', a month earlier' if before else '')
    for r in rows36:
        if keep is None or keep(r): cell[r['season']][r['group']].append(u30(float(r[name]), 4))
    return dict(zip(sorted(cell), money33([mv([mv(v) for v in cell[y].values()]) for y in sorted(cell)], 4)))
def gap36(a, b2, before=False, keep=None): x, z = sure36(a, before, keep), sure36(b2, before, keep); return {y: x[y] - z[y] for y in x}
def ends36(name, d, o, plain=False):                                                 # mean, both ends of the combined interval, signs of the harvests, range without one harvest
    y = list(d.values()); n_ = len(y); chk('v1.36 ' + name, mv(y), o['mean'], tol=1e-4)
    if any(abs(v) > 1e-9 for v in y):
        for i_, e in enumerate(quick33(y)): chk(f'v1.36 {name}: end {i_}', e, o['wide90'][i_], tol=0.03 + 0.03 * max(abs(v) for v in o['wide90']))
    if plain: return
    one_ = [(sum(y) - v) / (n_ - 1) for v in y]; L_ = o['leave_one_out']
    for what, mine, theirs in (('harvests above zero', sum(v > 1e-9 for v in y), o['positive']), ('harvests below zero', sum(v < -1e-9 for v in y), o['negative'])): chk(f'v1.36 {name}: {what}', mine, theirs, tol=0.5)
    for what, mine, theirs in (('lowest', min(one_), L_['min']), ('highest', max(one_), L_['max'])): chk(f'v1.36 {name}: {what} mean without one harvest', mine, theirs, tol=1e-4)
NEW36 = {'N - H': gap36('N', 'H'), 'D - N': gap36('D', 'N')}; two36 = lambda r: r['group'] in ('barley', 'oats'); s1_, s2_ = pick36(J36, 'step 1'), pick36(J36, 'step 2'); ends36('step 1, N - H', NEW36['N - H'], s1_); ends36('step 2, D - N', NEW36['D - N'], s2_)
slope36 = sum(NEW36['N - H'][y] * old36[y]['N - H'] for y in Y36) / sum(old36[y]['N - H'] ** 2 for y in Y36); chk('v1.36 T6: slope of the line through zero', slope36, J36['T6, slope and correlation']['slope'], tol=1e-5); chk('v1.36 T6: correlation', st_.correlation([NEW36['N - H'][y] for y in Y36], [old36[y]['N - H'] for y in Y36]), J36['T6, slope and correlation']['correlation'], tol=1e-5)
for k, d_ in (('T1', gap36('N', 'H', True)), ('T2', gap36('Z', 'H')), ('T3', gap36('D', 'M')), ('T4', gap36('N', 'N x 0.5')), ('T5', gap36('N', 'H', keep=two36)), ('T6', {y: v - slope36 * old36[y]['N - H'] for y, v in NEW36['N - H'].items()})): ends36(k, d_, pick36(J36['other tests'], k))
for k in ('N - Y', 'O - H', 'O - D'): ends36(k, gap36(*k.split(' - ')), pick36(J36['fixed in advance, without a test'], k))
a_, b_ = s1_['wide90'], s2_['wide90']; chk('v1.36: the case of the protocol', 4 if a_[1] < 0 else 3 if a_[0] <= 0 else 1 if b_[0] > -0.25 and b_[1] < 0.25 else 2, J36['reading']['case'], tol=0.5)
p36, run36 = sorted(J36['other tests, p']['p'].items(), key=lambda x: x[1]), 0.0
for i_, (k, v) in enumerate(p36): run36 = max(run36, min(1.0, (6 - i_) * v)); chk(f'v1.36 {k[:2]}: p corrected for six tests', run36, J36['other tests, p']['p, corrected (Holm)'][k], tol=1e-9); chk(f'v1.36 {k[:2]}: p, larger of the two methods', v, pick36(J36['other tests'], k[:2])['p_both']['above_zero'], tol=1e-9)
E08 = J36['the harvest of 2008']
for before in (False, True):
    for k, s_ in (('N - H', 1), ('O - H', -1), ('Z - H', -1), ('Y - H', -1)):
        a, b2 = k.split(' - '); v = gap36(a, b2, before)[2008]; o = E08[T33[before]]; chk(f"v1.36 harvest of 2008, {'a month before, ' if before else ''}{k}", v, o['all crops'][k], tol=1e-4); chk(f"v1.36 harvest of 2008, {'a month before, ' if before else ''}{k}: sign as expected", v * s_ > 0, o['sign as expected'][k], tol=0.5)
        for c_ in CR36: chk(f"v1.36 harvest of 2008, {'a month before, ' if before else ''}{k}, {c_}", gap36(a, b2, before, lambda r: r['group'] == c_)[2008], o['each crop'][c_][k], tol=1e-4)
PA36 = (('total', 'D', 'M'), ('diversification', 'H', 'M'), ('magnitude', 'N', 'H'), ('shape', 'D', 'N'), ('magnitude from past errors', 'Z', 'H'), ('the size, one sale, over half at harvest', 'O', 'H'), ('size of today over the usual size', 'N', 'Y'))
for part, keep_ in [(c_, (lambda r, c_=c_: r['group'] == c_)) for c_ in CR36] + [('harvests 1984 to 2004', lambda r: r['season'] < 2005), ('harvests 2005 to 2025', lambda r: r['season'] > 2004)]:
    for k, a, b2 in PA36: ends36(f'{part}, {k}', gap36(a, b2, keep=keep_), T36['compare']['N - Y by period, with the usual size of all earlier harvests'][part] if b2 == 'Y' and part.startswith('harvests') else D36['parts of the data'][part][k], plain=True)      # in second_test.json the usual size of the later period starts again in 2005 (external_us2/compare.py)
for before in (False, True):
    for k, a, b2 in PA36[:5]: ends36(f"{'a month before, ' if before else ''}gamma 4, {k}", gap36(a, b2, before), D36['split'][T33[before]]['4'][k], plain=True)
    for k in ('N - H', 'D - H', 'O - H', 'Z - H', 'Y - H', 'O - D'): ends36(f"{'a month before, ' if before else ''}gamma 4, {k}, without 2008", gap36(*k.split(' - '), before, lambda r: r['season'] != 2008), D36['over half at harvest, with and without 2008'][T33[before]]['4'][k]['without 2008'], plain=True)
for k, o in T36['compare']['pairs'].items():
    d_ = gap36(*k.split(' - ')); ends36(f'{k}, new crops', d_, o['new crops'], plain=True); ends36(f'{k}, first three crops', {y: old36[y][k] for y in Y36}, o['first three crops'], plain=True)
    n_ = len(CR36); ends36(f'{k}, first and new crops together', {y: (3 * old36[y][k] + n_ * d_[y]) / (3 + n_) for y in Y36}, D36['first and new crops together, every crop with the same weight'][k], plain=True)
for c_ in CR36: ends36(f'N - H, {c_} in the figure', gap36('N', 'H', keep=lambda r: r['group'] == c_), T36['compare']['single crops, N - H'][c_], plain=True)
for c_ in ('wheat', 'corn', 'soybeans'): ends36(f'N - H, {c_} in the figure', {y: old36[y][f'N - H {c_}'] for y in Y36}, T36['compare']['single crops, N - H'][c_], plain=True)
def after36(path, cases):                                                           # crop -> state -> harvest -> prices of the harvest month and the eight months after it, relative to the harvest month
    price, first, out = {}, {}, defaultdict(lambda: defaultdict(dict))
    with open(path, newline='') as f_:
        for r in csv_.DictReader(f_): price[r['unique_id'], int(r['ym'][:4]) * 12 + int(r['ym'][5:7]) - 1] = float(r['y']); first[r['unique_id']] = int(r['base']) - 1
    for c_, u, y in cases: t = 12 * y + first[u]; out[c_][u][y] = [price[u, t + k] / price[u, t] for k in range(9)]
    return out
X36 = {**after36(B + '../external_us/data/us_panel.csv', keys29), **after36(DIR36 + 'data/us_panel.csv', [(r['group'], r['place'], r['season']) for r in rows36])}; Q36 = T36['compare']
for c_, d_ in X36.items():
    for k in range(9): chk(f'v1.36 {c_}, harvest of 2008: price after {k} months, harvest month = 100', 100 * mv([o[2008][k] for o in d_.values() if 2008 in o]), Q36['harvest of 2008: average price, harvest month = 100'][c_][k], tol=1e-4)
    chk(f'v1.36 {c_}: standard deviation of the log price change over four months', mv([st_.stdev(math.log(v[4]) for v in o.values()) for o in d_.values()]), Q36['standard deviation of the log price change over the four months after the harvest month, mean of the states'][c_], tol=1e-6)
for c_ in CR36: v_ = [r['V M'] for r in rows36 if r['group'] == c_]; chk(f'v1.36 {c_}: state-seasons in which the median waits, percent', 100 * sum(float(x) != 1.0 for x in v_) / len(v_), Q36['state-seasons in which the median’s advice waits beyond the harvest month, percent'][c_], tol=1e-9)
low36 = sorted(Y36, key=NEW36['N - H'].get)[:5]; chk('v1.36: the five harvests with the largest losses are the same', len({str(y) for y in low36} & set(Q36['harvests with the largest losses of N against H'])), 5, tol=0.5)
for y in low36:
    for c_, v in Q36['harvests with the largest losses of N against H'][str(y)].items(): chk(f'v1.36 N - H, harvest of {y}, {c_}', (NEW36['N - H'] if c_ == 'all' else gap36('N', 'H', keep=lambda r: r['group'] == c_))[y], v, tol=1e-4)
with open(DIR36 + 'results/planning.json') as f_: plan36 = json.load(f_)['in the month of the sale']
for k, v in Q36['planned half of the interval of step 1'].items(): chk(f'v1.36 planned half of the interval, {k[:26]}', plan36[k]['half of the length of the interval, step 1'], v, tol=1e-9); chk(f'v1.36 planned chance of step 1, {k[:26]}', plan36[k]['step 1 holds'], Q36['planned chance of step 1'][k], tol=1e-9)
chk('v1.36: sales with another value in the second program', T36['check']['sales with another value'], 0, tol=0.5); chk('v1.36: everything agrees in the second program', T36['check']['everything agrees'], True, tol=0.5); chk('v1.36: sales compared by the second program', T36['check']['sales compared'], 16 * len(rows36), tol=0.5)
avg36 = json.load(open(DIR36 + 'results/check2_from_average.json')); chk('v1.36: sales that differ if the second program starts from the stored average (one tie)', avg36['sales with another value'], 1, tol=0.5); chk('v1.36: nothing else differs then', avg36['only the known tie differs'], True, tol=0.5)
share36 = avg36['share of the crop that the farmer N sells in the harvest month, percent']; chk('v1.36: share of the crop that N sells in the harvest month, both programs', share36['all crops'], D36['habits']['in the month of the sale']['4']['N']['share sold in the harvest month, percent'], tol=0.02); chk('v1.36: the same number in the paper', share36['oats'], T36['average']['share of the crop that the farmer N sells in the harvest month, percent']['oats'], tol=1e-9)

# ---------------------------------------------------------------- v1.38: two rules without any description of the risk (docs/analysis_spec_v1.38.md), from the stored sale months and the prices
# The values are computed here from the prices, and the months of the two rules from the prices and the medians; the distribution's months are those of the second program (simple_rules_check.py).
T38, K38 = N['simple'], N['simple_check']
with gzip_.open(R + 'results/simple_rules_sales.csv.gz', 'rt', newline='') as f_: rows38 = [{**r, 'season': int(r['season'])} for r in csv_.DictReader(f_)]
M38 = {'below': lambda v, b: 100.0 * (v < b - 1e-12), 'shortfall': lambda v, b: 100 * max(b - v, 0.0), 'revenue': lambda v, b: 100 * (v - 1)}
def quick38(x):                                                                  # quick33 with the rule of code/paired_tests.py for samples in which no harvest shows a difference: they count as no deviation (here only two to five harvests differ)
    quick33(x); x = np30.array(x, float); n = len(x); S_, I_ = FL33[n]; up = lambda z: float(np30.mean(S_ @ z >= z.sum() - 1e-9)); lo, hi = [x.min() - 1, x.mean()], [x.mean(), x.max() + 1]
    for _ in range(32):
        c = sum(lo) / 2; lo = [c, lo[1]] if up(x - c) <= 0.05 else [lo[0], c]; c = sum(hi) / 2; hi = [hi[0], c] if up(c - x) <= 0.05 else [c, hi[1]]
    B_ = x[I_]; sb = B_.std(1, ddof=1) / math.sqrt(n); t_ = np30.where(sb > 1e-12, (B_.mean(1) - x.mean()) / np30.where(sb > 1e-12, sb, 1.0), 0.0); se = x.std(ddof=1) / math.sqrt(n); a_, b_ = np30.quantile(t_, [0.05, 0.95])
    return min(lo[0], x.mean() - b_ * se), max(hi[1], x.mean() - a_ * se)
def year38(data, w, m, keep=None):
    cell = defaultdict(lambda: defaultdict(list))
    for r in rows38:
        if r['data'] == data and (keep is None or keep(r)): cell[r['season']][r['group']].append(M38[m](float(r['V ' + w]), float(r['b'])))
    return {y: mv([mv(v) for v in cell[y].values()]) for y in sorted(cell)}
for data, J_ in ((k, T38[k]) for k in ('Pakistan', 'first three crops', 'four new crops')):
    us_ = data != 'Pakistan'; mine38 = {(w, m): year38(data, w, m) for w in J_['levels'] for m in M38}; chk(f'v1.38 {data}: sales', sum(r['data'] == data for r in rows38), J_['sales'], tol=0.5); chk(f'v1.38 {data}: harvests', len(mine38['M', 'below']), J_['harvests'], tol=0.5)
    for w, o in J_['levels'].items():
        for m in M38: chk(f'v1.38 {data}, {w}: {m}', mv(list(mine38[w, m].values())), o[m], tol=1e-5)
        chk(f'v1.38 {data}, {w}: sales below the reference', sum(float(r['V ' + w]) < float(r['b']) - 1e-12 for r in rows38 if r['data'] == data), o['sales below the reference'], tol=0.5)
    for k, o in J_['comparisons'].items():
        a, b2 = k.split(' - '); chk(f'v1.38 {data}, {k}: sales in another month, percent', 100 * mv([float(r['k ' + a] != r['k ' + b2]) for r in rows38 if r['data'] == data]), o['another month, percent of sales'], tol=1e-9)
        for m in M38:
            y = [mine38[a, m][s_] - mine38[b2, m][s_] for s_ in mine38[a, m]]; y = [0.0 if abs(v) < 1e-9 else v for v in y]; q = o[m]; name = f'v1.38 {data}, {k}, {m}'; chk(name, mv(y), q['mean'], tol=1e-5)
            for what, n_ in (('positive', sum(v > 0 for v in y)), ('negative', sum(v < 0 for v in y)), ('zero', sum(v == 0 for v in y))): chk(f'{name}: {what}', n_, q[what], tol=0.5)
            if any(y):
                mine, theirs = (quick38(y), q['wide90']) if us_ else (SCM.interval(y), q['ci90'])
                for i_ in (0, 1): chk(f'{name}: end {i_}', mine[i_], theirs[i_], tol=0.03 + 0.03 * max(abs(v) for v in theirs))
    for s_, P_ in J_.get('other settings', {}).items():
        if not s_.startswith('only '): continue                                    # the other settings need sales that are not stored; the single crops are parts of the stored ones
        for k, o in P_['comparisons'].items():
            a, b2 = k.split(' - ')
            for m in M38: A_, B_ = (year38(data, w, m, lambda r, c_=s_[5:]: r['group'] == c_) for w in (a, b2)); chk(f'v1.38 {data}, {s_}, {k}, {m}', mv([A_[y] - B_[y] for y in A_]), o[m]['mean'], tol=1e-5)
price38 = {}
for path, d_ in ((B + '../external_us/data/us_panel.csv', 'first three crops'), (B + '../external_us2/data/us_panel.csv', 'four new crops')):
    with open(path, newline='') as f_:
        for r in csv_.DictReader(f_): price38[d_, r['unique_id'], int(r['ym'][:4]) * 12 + int(r['ym'][5:7]) - 1] = (float(r['y']), int(r['base']) - 1)
first38 = {(d_, u): v[1] for (d_, u, _), v in price38.items()}
with open(B + '../external_us/data/fedfunds.csv', newline='') as f_: rate38 = {int(r[0][:4]) * 12 + int(r[0][5:7]) - 1: float(r[1]) / 100 + 0.05 for r in list(csv_.reader(f_))[1:]}
wait38, value38 = 0, 0.0                                                              # rule B needs nothing but prices: its month and the value of every way are computed again here
for r in rows38:
    if r['data'] == 'Pakistan': continue
    t_ = 12 * r['season'] + first38[r['data'], r['place']]; p_ = [price38[r['data'], r['place'], t_ + k][0] / price38[r['data'], r['place'], t_][0] for k in range(9)]; worth = [(p_[k] * 0.997 ** k - 0.003 * k) / (1 + rate38[t_]) ** (k / 12) for k in range(9)]
    b_ = mv([price38[r['data'], r['place'], t_ - 12 * i][0] for i in range(1, 6)]) / price38[r['data'], r['place'], t_][0]; value38 = max(value38, abs(b_ - float(r['b'])), *(abs(worth[int(r['k ' + w])] - float(r['V ' + w])) for w in T38['four new crops']['levels']))
    wait38 += next((k for k in range(8) if worth[k] >= b_), 8) != int(r['k B'])
chk('v1.38: sales of rule B in another month, from the prices alone', wait38, 0, tol=0.5); chk('v1.38: largest difference in the value of a sale or in a reference price', value38, 0.0, tol=1e-7)
chk('v1.38: sales in another month in the second program', K38['sales in another month'], 0, tol=0.5); chk('v1.38: sales compared by the second program', len(rows38) * (len(T38['Pakistan']['levels']) - 2), K38['sales compared'], tol=0.5)      # all ways except the two of the recent errors

COUNT = (19858, 35)                                               # comparisons, and intervals left out: since v1.34 another number stops run_all.sh, so that a comparison cannot disappear in silence
print('\nALL MATCH' if ok_all and all(ok_all) else '\nSOME MISMATCH', f'({sum(ok_all)}/{len(ok_all)})', f'| intervals left out because they need all 13 harvests: {len(left_out)}')
if (len(ok_all), len(left_out)) != COUNT:
    print('the number of comparisons is not the expected one:', (len(ok_all), len(left_out)), 'instead of', COUNT); raise SystemExit(1)
if not all(ok_all):                                            # since v1.27 a failed check, or no check at all, stops run_all.sh
    raise SystemExit(1)
