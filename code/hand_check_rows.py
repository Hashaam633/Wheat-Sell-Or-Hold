"""
Prints a few rows for a co-author to recompute by hand or in Excel (added in v1.18, for the independent reproduction).
Each block gives the inputs, the formula and the value stored in results/; the co-author recomputes the value and compares.
  1. the value of one sale (decisions_v3.py, Equation 3 of the paper)
  2. the 2024 season-level difference behind H1 (CE reading, gamma 2)
  3. the quantile score of one forecast (score_benchmark.py)
  4. the sign-flip p-value of H1 from its nonzero season differences
"""
import csv
import gzip
import itertools
import json

from paths import DERIVED, RESULTS

# 1. one sale: ensemble+R, point advice, Lahore, 2024 (rule B, gamma 2, base costs)
rows = {}
with gzip.open(RESULTS + 'decisions_v3_rows.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['tier'] == 'primary' and r['gamma'] == '2' and r['rule'] == 'B' and r['costs'] == 'base' and r['kbar'] == '8' and r['model'] == 'ens+R' and r['season'] == '2024':
            rows[(r['form'], r['unique_id'])] = r
price = {(r['unique_id'], r['ds'][:7]): float(r['y']) for r in csv.DictReader(open(DERIVED + 'colab_panel.csv'))}
rate = {r['month']: r['policy_rate_pct'] for r in csv.DictReader(open(DERIVED + 'monthly_panel.csv'))}
r0 = rows[('point', 'wfp_wheat_Lahore')]; k = int(float(r0['k']))
months = ['2024-05', '2024-06', '2024-07', '2024-08', '2024-09', '2024-10', '2024-11', '2024-12', '2025-01']
p_may, p_k = price[('wfp_wheat_Lahore', '2024-05')], price[('wfp_wheat_Lahore', months[k])]
r_ = float(rate['2024-05']) / 100 + 0.05
V = (p_k / p_may * (1 - 0.003) ** k - 0.003 * k) / (1 + r_) ** (k / 12)
print('1. ONE SALE (ensemble+R, point advice, Lahore, 2024)')
print(f'   May 2024 price {p_may:.2f}; sale month {months[k]} (k = {k} months after May), price {p_k:.2f}')
print(f'   interest rate r = policy rate in May 2024 ({rate["2024-05"]}%) + 5 points = {r_:.4f}; loss 0.3% a month; storage 0.003 of the May price a month')
print(f'   V = (P_k / P_May x (1 - 0.003)^k - 0.003 k) / (1 + r)^(k/12) = {V:.6f}   stored: {float(r0["V"]):.6f}')

# 2. the 2024 season-level difference behind H1 (CE reading)
def ce2(v):
    return len(v) / sum(1 / x for x in v) - 1
vp = [float(rows[('prob', u)]['V']) for u in sorted({u for _, u in rows})]
vq = [float(rows[('point', u)]['V']) for u in sorted({u for _, u in rows})]
st = json.load(open(RESULTS + 'season_table.json'))['primary']['H1 (CE)']['by_season']['2024']
print('\n2. H1, 2024 SEASON (gamma 2: CE = 1 / mean(1/V) - 1 over the five markets)')
print('   markets:', ', '.join(u.replace('wfp_wheat_', '') for u in sorted({u for _, u in rows})))
print('   V, probabilistic advice:', ', '.join(f'{x:.6f}' for x in vp))
print('   V, point advice:        ', ', '.join(f'{x:.6f}' for x in vq))
print(f'   100 x (CE_prob - CE_point) = {100 * (ce2(vp) - ce2(vq)):.4f}   stored (Table S23): {st:.4f}')

# 3. the quantile score of one forecast: SARIMA, Lahore, origin May 2025, 3 months ahead
QL = [round(0.05 * i, 2) for i in range(1, 20)]
for r in csv.DictReader(gzip.open(RESULTS + 'decision_quantiles.csv.gz', 'rt')):
    if r['model'] == 'sarima' and r['unique_id'] == 'wfp_wheat_Lahore' and r['o'] == '2025-05' and r['h'] == '3':
        q = [float(r[f'q{x:.2f}']) for x in QL]; y = float(r['y']); break
qs = 2 * sum(max(t * (y - qq), (t - 1) * (y - qq)) for t, qq in zip(QL, q)) / len(QL)
print('\n3. QUANTILE SCORE (SARIMA, Lahore, origin May 2025, h = 3; log price ratios)')
print('   y =', f'{y:.5f}'); print('   quantiles 0.05 ... 0.95 =', ', '.join(f'{x:.5f}' for x in q))
st_qs = next(float(r['qs']) for r in csv.DictReader(gzip.open(RESULTS + 'scored_rows.csv.gz', 'rt'))
             if r['model'] == 'sarima' and r['unique_id'] == 'wfp_wheat_Lahore' and r['o'] == '2025-05' and r['h'] == '3')
print(f'   QS = 2 x mean over the 19 levels of max(t (y - q_t), (t - 1)(y - q_t)) = {qs:.5f}   stored: {st_qs:.5f}')

# 4. the sign-flip p-value of H1 (CE reading) from its nonzero season differences
d = [v for v in json.load(open(RESULTS + 'season_table.json'))['primary']['H1 (CE)']['by_season'].values() if abs(v) > 1e-9]
obs = sum(d); pats = list(itertools.product([-1, 1], repeat=len(d)))
n_ge = sum(1 for s in pats if sum(a * b for a, b in zip(s, d)) >= obs - 1e-9)
print('\n4. SIGN-FLIP p OF H1 (CE reading): seasons with a zero difference do not change the count')
print('   nonzero differences:', ', '.join(f'{x:+.2f}' for x in d), f'(sum {obs:+.2f})')
print(f'   sign patterns with a sum at least as large: {n_ge} of {len(pats)} -> p = {n_ge / len(pats):.3f}   stored: 0.50')
