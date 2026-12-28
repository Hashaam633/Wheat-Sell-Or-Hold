"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.
Since v1.26 the list follows the new abstract and conclusion, with the registered U.S. test (external_us/); since v1.28 also how often two methods
agree and the average shortfall; since v1.29 the shorter abstract and conclusion; since v1.30 the sales judged by utility; since v1.32 the distribution against the discount and U.S. wheat with the other reading
of the error window; since v1.33 the farmers between the median and the distribution, in sure amounts; since v1.34 in both orders (one sale by the size of the risk, half at harvest), so that none of them is given a share of the gain.

For each number: how it is printed, what it is, the result file, the entry in that file and the script that writes the file. The script
opens the file, rounds the entry as the paper does and stops if the result is not the printed number.
Output: docs/headline_numbers.csv
"""
import csv
import json
import os

from paths import RESULTS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'headline_numbers.csv')
A, C, AC = 'abstract', 'conclusion', 'abstract, conclusion'

pct = lambda v: f'{v:.0f}'
signed = lambda v: f'{v:+.2f}'.replace('-', '−')
count = lambda v: f'{v:d}'
one = lambda v: f'{v:.1f}'

RP, US = 'risk_pair.json', 'external_us/results/us_results.json'
UX, UE, WE = 'external_us/results/us_extra.json', 'external_us/results/us_edge.json', ['crops', 'with the month at the edge', 'wheat']
SP, IN = 'external_us/results/us_split.json', ['in the month of the sale', 'gamma', '4']
PK = 'value_split.json'
SO, SR = 'external_us/results/us_orders.json', ['in the month of the sale', 'right size minus a wrong size']
PR, S1, T4 = ['all crops', 'primary'], ['all crops', 'secondary', 'S1'], ['all crops', 'table4']
# (printed, format, where, what it is, file, path to the entry, script)
ROWS = [
    ('13', count, AC, 'harvests with a complete selling season in Pakistan', RP, ['pr36 - recal', 'mean', 'n'], 'risk_pair.py'),
    ('42', count, AC, 'U.S. harvests, 1984 to 2025, in the registered test', US, PR + ['n'], 'us_test.py'),
    ('60', count, C, 'market-seasons: five markets, 2013 to 2025 (Quetta from 2018)', RP, ['n_pairs'], 'risk_pair.py'),
    ('8', count, C, 'market-seasons in which the distribution and the median sell in different months (in words: eight)', 'gross_net.json', ['comparisons', 'D - M, eleven', 'changed'], 'gross_net.py'),
    ('−0.36', signed, C, 'planned test: distribution minus median, points of the harvest price (in words: no detectable gain)', 'risk_information.json', ['rules', 'B', 'recal', 'ar_mean_pp'], 'risk_information.py'),
    ('−2.48', signed, C, 'lower end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 0], 'risk_information.py'),
    ('+1.76', signed, C, 'upper end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 1], 'risk_information.py'),
    ('−0.04', signed, AC, 'registered test: recent errors minus distribution, points of the harvest price (printed without its sign: 0.04 less)', US, PR + ['mean'], 'us_test.py'),
    ('−0.49', signed, AC, 'lower end of its combined 90 percent interval (above −1: not worse by more than one point)', US, PR + ['wide90', 0], 'us_test.py'),
    ('+0.41', signed, AC, 'upper end of its combined 90 percent interval (below +1: equivalent within one point)', US, PR + ['wide90', 1], 'us_test.py'),
    ('−0.01', signed, C, 'registered test: distribution minus median (printed without its sign: 0.01 less)', US, S1 + ['mean'], 'us_test.py'),
    ('−0.35', signed, C, 'lower end of its combined 90 percent interval', US, S1 + ['wide90', 0], 'us_test.py'),
    ('+0.31', signed, C, 'upper end of its combined 90 percent interval', US, S1 + ['wide90', 1], 'us_test.py'),
    ('−0.55', signed, C, 'recent errors minus distribution, U.S. wheat alone', US, ['wheat', 'primary', 'mean'], 'us_test.py'),
    ('−1.10', signed, C, 'lower end of its combined 90 percent interval', US, ['wheat', 'primary', 'wide90', 0], 'us_test.py'),
    ('−0.04', signed, C, 'upper end of its combined 90 percent interval', US, ['wheat', 'primary', 'wide90', 1], 'us_test.py'),
    ('−0.37', signed, C, 'the same if the forecasts issued exactly 36 months before also count as recent (in words: less clearly with another error window)', UE, WE + ['mean'], 'us_edge.py'),
    ('−0.98', signed, C, 'lower end of its combined 90 percent interval', UE, WE + ['wide90', 0], 'us_edge.py'),
    ('+0.18', signed, C, 'upper end of its combined 90 percent interval (above zero)', UE, WE + ['wide90', 1], 'us_edge.py'),
    ('+1.06', signed, AC, 'gain of the distribution (sales in parts) over its median taken literally, United States, risk aversion 4, sure amount in percent of the harvest price (abstract: 1.1)', SP, IN + ['total', 'sure', 'mean'], 'us_split.py'),
    ('+0.25', signed, C, 'lower end of its combined 90 percent interval', SP, IN + ['total', 'sure', 'wide90', 0], 'us_split.py'),
    ('+2.28', signed, C, 'upper end of its combined 90 percent interval', SP, IN + ['total', 'sure', 'wide90', 1], 'us_split.py'),
    ('+1.13', signed, AC, 'one sale of the whole crop by the size of the risk (a normal distribution with the variance of the recalibrated one) over the median (abstract: +1.1)', SO, IN + ['the size, one sale, over the median', 'sure', 'mean'], 'us_orders.py'),
    ('+0.28', signed, AC, 'lower end of its combined 90 percent interval (abstract: +0.3)', SO, IN + ['the size, one sale, over the median', 'sure', 'wide90', 0], 'us_orders.py'),
    ('+2.26', signed, AC, 'upper end of its combined 90 percent interval (abstract: +2.3)', SO, IN + ['the size, one sale, over the median', 'sure', 'wide90', 1], 'us_orders.py'),
    ('+0.72', signed, AC, 'half of the crop sold at harvest and half on the median’s advice, over the median (nothing known about the risk) (abstract: +0.7)', SO, IN + ['half at harvest over the median', 'sure', 'mean'], 'us_orders.py'),
    ('−0.18', signed, AC, 'lower end of its combined 90 percent interval (abstract: −0.2)', SO, IN + ['half at harvest over the median', 'sure', 'wide90', 0], 'us_orders.py'),
    ('+1.90', signed, AC, 'upper end of its combined 90 percent interval (abstract: +1.9)', SO, IN + ['half at harvest over the median', 'sure', 'wide90', 1], 'us_orders.py'),
    ('+0.41', signed, C, 'one sale by the size of the risk over half at harvest', SO, IN + ['the size, one sale, over half at harvest', 'sure', 'mean'], 'us_orders.py'),
    ('+0.11', signed, C, 'lower end of its combined 90 percent interval', SO, IN + ['the size, one sale, over half at harvest', 'sure', 'wide90', 0], 'us_orders.py'),
    ('+0.73', signed, C, 'upper end of its combined 90 percent interval', SO, IN + ['the size, one sale, over half at harvest', 'sure', 'wide90', 1], 'us_orders.py'),
    ('+0.39', signed, C, 'sales in parts by the size of the risk over half at harvest', SO, IN + ['then the size and the share', 'sure', 'mean'], 'us_orders.py'),
    ('+0.19', signed, C, 'lower end of its combined 90 percent interval', SO, IN + ['then the size and the share', 'sure', 'wide90', 0], 'us_orders.py'),
    ('+0.61', signed, C, 'upper end of its combined 90 percent interval', SO, IN + ['then the size and the share', 'sure', 'wide90', 1], 'us_orders.py'),
    ('−0.05', signed, AC, 'the shape: recalibrated against normal distribution of the same variance, both with sales in parts (abstract, in words: nothing detectable)', SP, IN + ['shape', 'sure', 'mean'], 'us_split.py'),
    ('−0.14', signed, AC, 'lower end of its combined 90 percent interval', SP, IN + ['shape', 'sure', 'wide90', 0], 'us_split.py'),
    ('+0.03', signed, AC, 'upper end of its combined 90 percent interval', SP, IN + ['shape', 'sure', 'wide90', 1], 'us_split.py'),
    ('+0.36', signed, C, 'sales in parts by the size of past errors over half at harvest', SP, IN + ['magnitude from past errors', 'sure', 'mean'], 'us_split.py'),
    ('+0.13', signed, C, 'lower end of its combined 90 percent interval', SP, IN + ['magnitude from past errors', 'sure', 'wide90', 0], 'us_split.py'),
    ('+0.59', signed, C, 'upper end of its combined 90 percent interval', SP, IN + ['magnitude from past errors', 'sure', 'wide90', 1], 'us_split.py'),
    ('−0.08', signed, AC, 'the shape of the distribution in Pakistan, risk aversion 4 (in words: nothing detectable)', PK, IN + ['shape', 'sure', 'mean'], 'value_split.py'),
    ('−0.41', signed, AC, 'lower end of its 90 percent interval', PK, IN + ['shape', 'sure', 'ci90', 0], 'value_split.py'),
    ('+0.21', signed, AC, 'upper end of its 90 percent interval', PK, IN + ['shape', 'sure', 'ci90', 1], 'value_split.py'),
    ('+0.16', signed, C, 'the size of the forecast over a quarter of it, compared directly: lower end of the combined interval (in words: a size that was far too small clearly cost money)', SO, SR + ['0.25', '4', 'sure', 'wide90', 0], 'us_orders.py'),
    ('−0.28', signed, C, 'the size of the forecast over twice the size: lower end of the combined interval (in words: only a size that was far too small)', SO, SR + ['2', '4', 'sure', 'wide90', 0], 'us_orders.py'),
    ('−0.37', signed, AC, 'distribution (sales in parts) over a sale at harvest, United States, risk aversion 4: lower end of the combined interval (in words: no strategy was reliably better)', SP, IN + ['over a harvest sale', 'D', 'sure', 'wide90', 0], 'us_split.py'),
    ('49', pct, C, 'percent of U.S. sales below the reference price, safety-first rule, median', US, T4 + ['SF|base|median', 'below_reference_pct'], 'us_test.py'),
    ('42', pct, C, 'the same with the distribution', US, T4 + ['SF|base|recal', 'below_reference_pct'], 'us_test.py'),
    ('45', pct, C, 'the same with the distribution when all methods share one fallback', US, T4 + ['SF|common fallback|recal', 'below_reference_pct'], 'us_test.py'),
    ('11.5', one, C, 'average shortfall over all U.S. sales, percent of the harvest price, median (in words: it did not always fall)', UX, ['shortfall', 'base', 'ways', 'median', 'average'], 'us_extra.py'),
    ('12.2', one, C, 'the same with the distribution and its own fallback', UX, ['shortfall', 'base', 'ways', 'recal', 'average'], 'us_extra.py'),
    ('11.3', one, C, 'the same with the distribution and a shared fallback', UX, ['shortfall', 'common fallback', 'ways', 'recal', 'average'], 'us_extra.py'),
]


def entry(file, path):
    v = json.load(open(os.path.join(os.path.dirname(OUT), '..', file) if file.startswith('external_us/') else RESULTS + file))
    for p in path:
        v = v[p]
    return v


def main():
    out, bad = [], []
    for printed, form, where, what, file, path, script in ROWS:
        v = entry(file, path); shown = form(v); bad += [] if shown == printed else [(printed, shown, file, path)]
        us = file.startswith('external_us/'); out.append([printed, where, what, file if us else f'results/{file}', ' > '.join(map(str, path)), f"{'external_us' if us else 'code'}/{script}", repr(v)])
    assert not bad, bad
    with open(OUT, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['printed', 'where', 'what', 'file', 'entry', 'script', 'unrounded']); w.writerows(out)
    print(len(out), 'numbers traced to', len({r[3] for r in out}), 'files; every one rounds to what is printed')


if __name__ == '__main__':
    main()
