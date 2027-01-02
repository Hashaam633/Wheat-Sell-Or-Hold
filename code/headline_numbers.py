"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.
Since v1.26 the list follows the new abstract and conclusion, with the registered U.S. test (external_us/); since v1.28 also how often two methods
agree and the average shortfall; since v1.29 the shorter abstract and conclusion; since v1.30 the sales judged by utility; since v1.32 the distribution against the discount and U.S. wheat with the other reading
of the error window; since v1.33 the farmers between the median and the distribution, in sure amounts; since v1.34 in both orders (one sale by the size of the risk, half at harvest), so that none of them is given a share of the gain; since v1.35 with
sales in parts by the size of the risk against half at harvest first, in both countries, and shorter conclusions; since v1.36 with the second registered U.S. test (external_us2/), which did not confirm this lead;
since v1.38 with the simple rules for the farmer who avoids low prices and the numbers of the four new crops next to those of the first three.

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
names = lambda v: str(len(v))
ten = lambda v: f'{v:.1f}'

RP, US = 'risk_pair.json', 'external_us/results/us_results.json'
SP, IN = 'external_us/results/us_split.json', ['in the month of the sale', 'gamma', '4']
PK = 'value_split.json'
SO = 'external_us/results/us_orders.json'
S2, K1, K2 = 'external_us2/results/second_test.json', ['registered', 'step 1, N - H: by the size of the risk, over half at harvest'], ['registered', 'step 2, D - N: shape of the distribution']
T3, FT = ['registered', 'other tests', 'T3 the whole gain over the median, D - M'], ['described', 'first test on the new crops: average revenue, one sale, risk aversion 2']
SR, OLD3, NEW4 = 'simple_rules.json', ['first three crops', 'levels'], ['four new crops', 'levels']
PR, S1, T4 = ['all crops', 'primary'], ['all crops', 'secondary', 'S1'], ['all crops', 'table4']
# (printed, format, where, what it is, file, path to the entry, script)
ROWS = [
    ('42', count, AC, 'U.S. harvests, 1984 to 2025, in the first registered test', US, PR + ['n'], 'us_test.py'),
    ('60', count, C, 'market-seasons: five markets, 2013 to 2025 (Quetta from 2018)', RP, ['n_pairs'], 'risk_pair.py'),
    ('8', count, C, 'market-seasons in which the distribution and the median sell in different months (in words: eight)', 'gross_net.json', ['comparisons', 'D - M, eleven', 'changed'], 'gross_net.py'),
    ('−0.36', signed, C, 'planned test: distribution minus median, points of the harvest price (in words: no detectable gain)', 'risk_information.json', ['rules', 'B', 'recal', 'ar_mean_pp'], 'risk_information.py'),
    ('−2.48', signed, C, 'lower end of its 90 percent interval (in words: gains and losses of about two points remain open)', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 0], 'risk_information.py'),
    ('+1.76', signed, C, 'upper end of its 90 percent interval (in words, as above)', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 1], 'risk_information.py'),
    ('−0.04', signed, AC, 'registered test: recent errors minus distribution, points of the harvest price (printed without its sign: 0.04 less)', US, PR + ['mean'], 'us_test.py'),
    ('−0.49', signed, AC, 'lower end of its combined 90 percent interval (above −1: not worse by more than one point)', US, PR + ['wide90', 0], 'us_test.py'),
    ('+0.41', signed, AC, 'upper end of its combined 90 percent interval (below +1: equivalent within one point)', US, PR + ['wide90', 1], 'us_test.py'),
    ('−0.35', signed, C, 'registered test: distribution minus median, lower end of the combined 90 percent interval (in words: equivalent in the same sense)', US, S1 + ['wide90', 0], 'us_test.py'),
    ('+0.31', signed, C, 'its upper end', US, S1 + ['wide90', 1], 'us_test.py'),
    ('−1.10', signed, C, 'recent errors minus distribution, U.S. wheat alone: lower end (in words: equivalence not shown for single crops)', US, ['wheat', 'primary', 'wide90', 0], 'us_test.py'),
    ('+1.24', signed, C, 'the same for corn alone: upper end (in words, as above)', US, ['corn', 'primary', 'wide90', 1], 'us_test.py'),
    ('+1.06', signed, C, 'gain of the distribution (sales in parts) over its median taken literally, the three crops of the first U.S. test, risk aversion 4, sure amount (certainty equivalent) in percent of the harvest price (exploratory)', SP, IN + ['total', 'sure', 'mean'], 'us_split.py'),
    ('+0.25', signed, C, 'lower end of its combined 90 percent interval', SP, IN + ['total', 'sure', 'wide90', 0], 'us_split.py'),
    ('+2.28', signed, C, 'upper end of its combined 90 percent interval', SP, IN + ['total', 'sure', 'wide90', 1], 'us_split.py'),
    ('+0.39', signed, AC, 'sales in parts by the size of the risk (a normal distribution with the variance of the recalibrated one) over half at harvest, the three crops of the first U.S. test (exploratory)', SO, IN + ['then the size and the share', 'sure', 'mean'], 'us_orders.py'),
    ('+0.19', signed, AC, 'lower end of its combined 90 percent interval', SO, IN + ['then the size and the share', 'sure', 'wide90', 0], 'us_orders.py'),
    ('+0.61', signed, AC, 'upper end of its combined 90 percent interval', SO, IN + ['then the size and the share', 'sure', 'wide90', 1], 'us_orders.py'),
    ('4', names, AC, 'crops of the second registered test (in words: four other crops; with winter wheat, corn and soybeans the seven crops of the abstract)', S2, ['crops'], 'second_test.py'),
    ('42', count, AC, 'harvests of the second registered test', S2, ['harvests'], 'second_test.py'),
    ('3', count, AC, 'the case of its protocol: step 1 does not hold (in words: did not confirm this)', S2, ['registered', 'reading', 'case'], 'second_test.py'),
    ('+0.39', signed, AC, 'second registered test, step 1: sales in parts by the size of the risk over half at harvest, percent of the harvest price', S2, K1 + ['mean'], 'second_test.py'),
    ('−0.17', signed, AC, 'lower end of its combined 90 percent interval (below 0: not confirmed)', S2, K1 + ['wide90', 0], 'second_test.py'),
    ('+0.84', signed, AC, 'upper end of its combined 90 percent interval', S2, K1 + ['wide90', 1], 'second_test.py'),
    ('+0.35', signed, C, 'gain of the distribution (sales in parts) over its median taken literally on the four new crops, risk aversion 4 (test T3 of the second test, which does not hold)', S2, T3 + ['mean'], 'second_test.py'),
    ('−0.37', signed, C, 'lower end of its combined 90 percent interval', S2, T3 + ['wide90', 0], 'second_test.py'),
    ('+1.34', signed, C, 'upper end of its combined 90 percent interval', S2, T3 + ['wide90', 1], 'second_test.py'),
    ('−0.34', signed, C, 'the four new crops: recent errors minus distribution, average revenue (described, no test)', S2, FT + ['recent errors - distribution', 'mean'], 'second_test.py'),
    ('−0.98', signed, C, 'lower end of its combined 90 percent interval', S2, FT + ['recent errors - distribution', 'wide90', 0], 'second_test.py'),
    ('+0.26', signed, C, 'upper end of its combined 90 percent interval', S2, FT + ['recent errors - distribution', 'wide90', 1], 'second_test.py'),
    ('−0.23', signed, C, 'the four new crops: distribution minus median, average revenue (described, no test)', S2, FT + ['distribution - median', 'mean'], 'second_test.py'),
    ('−0.61', signed, C, 'lower end of its combined 90 percent interval', S2, FT + ['distribution - median', 'wide90', 0], 'second_test.py'),
    ('+0.13', signed, C, 'upper end of its combined 90 percent interval', S2, FT + ['distribution - median', 'wide90', 1], 'second_test.py'),
    ('−0.05', signed, C, 'the shape: recalibrated against normal distribution of the same variance, both with sales in parts, first three U.S. crops (in words: nothing detectable)', SP, IN + ['shape', 'sure', 'mean'], 'us_split.py'),
    ('−0.14', signed, C, 'lower end of its combined 90 percent interval', SP, IN + ['shape', 'sure', 'wide90', 0], 'us_split.py'),
    ('+0.03', signed, C, 'upper end of its combined 90 percent interval', SP, IN + ['shape', 'sure', 'wide90', 1], 'us_split.py'),
    ('−0.08', signed, C, 'the shape of the distribution in Pakistan, risk aversion 4 (in words: nothing that we could detect)', PK, IN + ['shape', 'sure', 'mean'], 'value_split.py'),
    ('−0.41', signed, C, 'lower end of its 90 percent interval', PK, IN + ['shape', 'sure', 'ci90', 0], 'value_split.py'),
    ('+0.21', signed, C, 'upper end of its 90 percent interval', PK, IN + ['shape', 'sure', 'ci90', 1], 'value_split.py'),
    ('−0.04', signed, C, 'the shape on the four new crops (in words, as above; step 2 of the second test, which its protocol does not read as a test because step 1 does not hold)', S2, K2 + ['mean'], 'second_test.py'),
    ('−0.11', signed, C, 'lower end of its combined 90 percent interval', S2, K2 + ['wide90', 0], 'second_test.py'),
    ('+0.03', signed, C, 'upper end of its combined 90 percent interval', S2, K2 + ['wide90', 1], 'second_test.py'),
    ('49', pct, AC, 'percent of U.S. sales below the reference price, safety-first rule, median (abstract: in words, fewer)', US, T4 + ['SF|base|median', 'below_reference_pct'], 'us_test.py'),
    ('42', pct, AC, 'the same with the distribution', US, T4 + ['SF|base|recal', 'below_reference_pct'], 'us_test.py'),
    ('45', pct, AC, 'the same with the distribution when all methods share one fallback', US, T4 + ['SF|common fallback|recal', 'below_reference_pct'], 'us_test.py'),
    ('40', pct, AC, 'the same if the farmer uses no forecast and waits until a sale reaches the reference price (abstract: in words, no fewer with the distribution; exploratory)', SR, OLD3 + ['B', 'below'], 'simple_rules.py'),
    ('45', pct, AC, 'the same if the farmer sells once a sale reaches the reference price and otherwise follows the median (exploratory)', SR, OLD3 + ['A', 'below'], 'simple_rules.py'),
    ('37.2', ten, C, 'the four new crops, waiting until a sale reaches the reference price (in words: also on the new crops)', SR, NEW4 + ['B', 'below'], 'simple_rules.py'),
    ('38.0', ten, C, 'the four new crops, distribution with its own fallback (in words, as above)', SR, NEW4 + ['D own', 'below'], 'simple_rules.py'),
    ('41.5', ten, C, 'the four new crops, selling once a sale reaches the reference price, otherwise the median’s advice (in words, as above)', SR, NEW4 + ['A', 'below'], 'simple_rules.py'),
    ('41.9', ten, C, 'the four new crops, distribution with the shared fallback (in words, as above)', SR, NEW4 + ['D shared', 'below'], 'simple_rules.py'),
    ('2', count, C, 'sales below cost in Pakistan, of 60, waiting until a sale covers the cost; as many as with the distribution (in words: also in Pakistan)', SR, ['Pakistan', 'levels', 'B', 'sales below the reference'], 'simple_rules.py'),
    ('7', count, C, 'the same, selling once a sale covers the cost, otherwise the median’s advice; as many as with the distribution and the shared fallback', SR, ['Pakistan', 'levels', 'A', 'sales below the reference'], 'simple_rules.py'),
]


def entry(file, path):
    v = json.load(open(os.path.join(os.path.dirname(OUT), '..', file) if file.startswith('external_us') else RESULTS + file))
    for p in path:
        v = v[p]
    return v


def main():
    out, bad = [], []
    for printed, form, where, what, file, path, script in ROWS:
        v = entry(file, path); shown = form(v); bad += [] if shown == printed else [(printed, shown, file, path)]
        us = file.startswith('external_us'); out.append([printed, where, what, file if us else f'results/{file}', ' > '.join(map(str, path)), f"{file.split('/')[0] if us else 'code'}/{script}", ', '.join(v) if isinstance(v, dict) else repr(v)])
    assert not bad, bad
    with open(OUT, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['printed', 'where', 'what', 'file', 'entry', 'script', 'unrounded']); w.writerows(out)
    print(len(out), 'numbers traced to', len({r[3] for r in out}), 'files; every one rounds to what is printed')


if __name__ == '__main__':
    main()
