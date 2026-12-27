"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.
Since v1.26 the list follows the new abstract and conclusion, with the registered U.S. test (external_us/); since v1.28 also how often two methods
agree and the average shortfall; since v1.29 the shorter abstract and conclusion; since v1.30 the sales judged by utility, since v1.31 also with all past errors.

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
signed1 = lambda v: f'{v:+.1f}'.replace('-', '−')

RP, US = 'risk_pair.json', 'external_us/results/us_results.json'
UX, UU, G4 = 'external_us/results/us_extra.json', 'external_us/results/us_utility.json', ['gamma', '4', 'utility', 'D - M']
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
    ('−0.04', signed, AC, 'registered test: recent errors minus distribution, points of the harvest price (abstract, in words: equivalent within one percent)', US, PR + ['mean'], 'us_test.py'),
    ('−0.49', signed, AC, 'lower end of its combined 90 percent interval (above −1: not worse by more than one point)', US, PR + ['wide90', 0], 'us_test.py'),
    ('+0.41', signed, AC, 'upper end of its combined 90 percent interval (below +1: equivalent within one point)', US, PR + ['wide90', 1], 'us_test.py'),
    ('−0.01', signed, AC, 'registered test: distribution minus median (in words: equivalent within one point)', US, S1 + ['mean'], 'us_test.py'),
    ('−0.35', signed, AC, 'lower end of its combined 90 percent interval', US, S1 + ['wide90', 0], 'us_test.py'),
    ('+0.31', signed, AC, 'upper end of its combined 90 percent interval', US, S1 + ['wide90', 1], 'us_test.py'),
    ('−0.55', signed, AC, 'recent errors minus distribution, U.S. wheat alone', US, ['wheat', 'primary', 'mean'], 'us_test.py'),
    ('−1.10', signed, AC, 'lower end of its combined 90 percent interval', US, ['wheat', 'primary', 'wide90', 0], 'us_test.py'),
    ('−0.04', signed, AC, 'upper end of its combined 90 percent interval', US, ['wheat', 'primary', 'wide90', 1], 'us_test.py'),
    ('−0.02', signed, AC, 'gain of the distribution over its median by utility, United States, risk aversion 1 (in words: about zero)', UU, ['gamma', '1', 'utility', 'D - M', 'mean'], 'us_utility.py'),
    ('+1.02', signed, AC, 'the same with risk aversion 4 (abstract: 1.0)', UU, G4 + ['mean'], 'us_utility.py'),
    ('+0.14', signed, AC, 'lower end of its combined 90 percent interval (abstract: 0.1)', UU, G4 + ['wide90', 0], 'us_utility.py'),
    ('+2.15', signed, AC, 'upper end of its combined 90 percent interval (abstract: 2.2)', UU, G4 + ['wide90', 1], 'us_utility.py'),
    ('−10.4', signed1, A, 'mean of the worst fifth of the U.S. sales over a sale at harvest, median (abstract, in words: less severe losses)', UU, ['gamma', '4', 'tails', 'median', 'worst fifth'], 'us_utility.py'),
    ('−5.6', signed1, A, 'the same with the distribution, risk aversion 4', UU, ['gamma', '4', 'tails', 'recal', 'worst fifth'], 'us_utility.py'),
    ('+0.71', signed, AC, 'gain of the recent errors over the median by utility, risk aversion 4 (in words: most of the gain)', UU, ['gamma', '4', 'utility', 'R - M', 'mean'], 'us_utility.py'),
    ('+0.83', signed, AC, 'the same for all past errors (in words: most of the gain; came close)', UU, ['gamma', '4', 'utility', 'A - M', 'mean'], 'us_utility.py'),
    ('+0.97', signed, C, 'the same for one discount computed from them', UU, ['gamma', '4', 'utility', 'S - M', 'mean'], 'us_utility.py'),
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
