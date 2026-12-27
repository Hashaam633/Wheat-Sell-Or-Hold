"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.
Since v1.26 the list follows the new abstract and conclusion, with the registered U.S. test (external_us/); since v1.28 also how often two methods
agree and the average shortfall; since v1.29 the shorter abstract and conclusion; since v1.30 the sales judged by utility; since v1.32 the distribution against the discount and U.S. wheat with the other reading of the error window.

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
UX, UU, G4 = 'external_us/results/us_extra.json', 'external_us/results/us_utility.json', ['gamma', '4', 'utility', 'D - M']
UE, WE, SM, SD = 'external_us/results/us_edge.json', ['crops', 'with the month at the edge', 'wheat'], ['gamma', '4', 'utility', 'S - M'], ['gamma', '4', 'utility', 'S - D']
PR, S1, T4 = ['all crops', 'primary'], ['all crops', 'secondary', 'S1'], ['all crops', 'table4']
# (printed, format, where, what it is, file, path to the entry, script)
ROWS = [
    ('13', count, AC, 'harvests with a complete selling season in Pakistan', RP, ['pr36 - recal', 'mean', 'n'], 'risk_pair.py'),
    ('42', count, AC, 'U.S. harvests, 1984 to 2025, in the registered test', US, PR + ['n'], 'us_test.py'),
    ('60', count, C, 'market-seasons: five markets, 2013 to 2025 (Quetta from 2018)', RP, ['n_pairs'], 'risk_pair.py'),
    ('8', count, C, 'market-seasons in which the distribution and the median sell in different months (in words: eight)', 'gross_net.json', ['comparisons', 'D - M, eleven', 'changed'], 'gross_net.py'),
    ('−0.36', signed, AC, 'planned test: distribution minus median, points of the harvest price (abstract, in words: no detectable gain)', 'risk_information.json', ['rules', 'B', 'recal', 'ar_mean_pp'], 'risk_information.py'),
    ('−2.48', signed, AC, 'lower end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 0], 'risk_information.py'),
    ('+1.76', signed, AC, 'upper end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 1], 'risk_information.py'),
    ('−0.04', signed, AC, 'registered test: recent errors minus distribution, points of the harvest price (printed without its sign: 0.04 less)', US, PR + ['mean'], 'us_test.py'),
    ('−0.49', signed, AC, 'lower end of its combined 90 percent interval (above −1: not worse by more than one point)', US, PR + ['wide90', 0], 'us_test.py'),
    ('+0.41', signed, AC, 'upper end of its combined 90 percent interval (below +1: equivalent within one point)', US, PR + ['wide90', 1], 'us_test.py'),
    ('−0.01', signed, AC, 'registered test: distribution minus median (conclusion, without its sign: 0.01 less; abstract, in words: no detectable revenue gain)', US, S1 + ['mean'], 'us_test.py'),
    ('−0.35', signed, AC, 'lower end of its combined 90 percent interval', US, S1 + ['wide90', 0], 'us_test.py'),
    ('+0.31', signed, AC, 'upper end of its combined 90 percent interval', US, S1 + ['wide90', 1], 'us_test.py'),
    ('−0.55', signed, AC, 'recent errors minus distribution, U.S. wheat alone (abstract, in words: favored the distribution)', US, ['wheat', 'primary', 'mean'], 'us_test.py'),
    ('−1.10', signed, AC, 'lower end of its combined 90 percent interval', US, ['wheat', 'primary', 'wide90', 0], 'us_test.py'),
    ('−0.04', signed, AC, 'upper end of its combined 90 percent interval', US, ['wheat', 'primary', 'wide90', 1], 'us_test.py'),
    ('−0.37', signed, AC, 'the same if the forecasts issued exactly 36 months before also count as recent (in words: less clearly with another error window)', UE, WE + ['mean'], 'us_edge.py'),
    ('−0.98', signed, AC, 'lower end of its combined 90 percent interval', UE, WE + ['wide90', 0], 'us_edge.py'),
    ('+0.18', signed, AC, 'upper end of its combined 90 percent interval (above zero)', UE, WE + ['wide90', 1], 'us_edge.py'),
    ('−0.02', signed, AC, 'gain of the distribution over its median by utility, United States, risk aversion 1 (in words: about zero)', UU, ['gamma', '1', 'utility', 'D - M', 'mean'], 'us_utility.py'),
    ('+1.02', signed, AC, 'the same with risk aversion 4 (abstract: 1.0)', UU, G4 + ['mean'], 'us_utility.py'),
    ('+0.14', signed, AC, 'lower end of its combined 90 percent interval (abstract: 0.1)', UU, G4 + ['wide90', 0], 'us_utility.py'),
    ('+2.15', signed, AC, 'upper end of its combined 90 percent interval (abstract: 2.2)', UU, G4 + ['wide90', 1], 'us_utility.py'),
    ('+0.97', signed, AC, 'gain of the discount over the median by utility, risk aversion 4 (abstract, in words: nearly as much)', UU, SM + ['mean'], 'us_utility.py'),
    ('+0.17', signed, C, 'lower end of its combined 90 percent interval', UU, SM + ['wide90', 0], 'us_utility.py'),
    ('+1.82', signed, C, 'upper end of its combined 90 percent interval', UU, SM + ['wide90', 1], 'us_utility.py'),
    ('−0.05', signed, AC, 'discount minus distribution by utility, risk aversion 4 (in words: what the full distribution adds is small)', UU, SD + ['mean'], 'us_utility.py'),
    ('−0.50', signed, C, 'lower end of its combined 90 percent interval (in words: and uncertain)', UU, SD + ['wide90', 0], 'us_utility.py'),
    ('+0.21', signed, C, 'upper end of its combined 90 percent interval', UU, SD + ['wide90', 1], 'us_utility.py'),
    ('−0.42', signed, AC, 'distribution over a sale at harvest by utility, risk aversion 4: lower end of the combined interval (in words: no advice was reliably better)', UU, ['gamma', '4', 'over a harvest sale', 'recal', 'utility', 'wide90', 0], 'us_utility.py'),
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
