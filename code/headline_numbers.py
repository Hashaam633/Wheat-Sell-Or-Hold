"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.
Since v1.26 the list follows the new abstract and conclusion, with the registered U.S. test (external_us/); since v1.28 also how often two methods
agree and the average shortfall; since v1.29 the shorter abstract and conclusion, with the range over the single states.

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
plain = lambda v: f'{v:.2f}'.replace('-', '−')
count = lambda v: f'{v:d}'
share = lambda v: f'{100 * v:.0f}'
one = lambda v: f'{v:.1f}'
signed1 = lambda v: f'{v:+.1f}'.replace('-', '−')

RP, AD, SP, US = 'risk_pair.json', 'decision_accounting.json', 'safety_proceeds.json', 'external_us/results/us_results.json'
GN, UX, CA = 'external_us/results/us_gross_net.json', 'external_us/results/us_extra.json', 'external_us/results/us_carry.json'
PR, S1, T4 = ['all crops', 'primary'], ['all crops', 'secondary', 'S1'], ['all crops', 'table4']
# (printed, format, where, what it is, file, path to the entry, script)
ROWS = [
    ('60', count, AC, 'market-seasons: five markets, 2013 to 2025 (Quetta from 2018)', RP, ['n_pairs'], 'risk_pair.py'),
    ('13', count, AC, 'harvests with a complete selling season', RP, ['pr36 - recal', 'mean', 'n'], 'risk_pair.py'),
    ('22', pct, AC, 'percent by which the recalibrated distribution scores better than its median alone, all 8,586 forecasts', 'matched_scores.json', ['all forecasts', 'ways', 'recal', 'below_median_pct'], 'matched_scores.py'),
    ('8', count, AC, 'market-seasons in which the distribution and the median sell in different months (in words: eight)', 'gross_net.json', ['comparisons', 'D - M, eleven', 'changed'], 'gross_net.py'),
    ('−0.36', signed, AC, 'planned test: distribution minus median, points of the harvest price', 'risk_information.json', ['rules', 'B', 'recal', 'ar_mean_pp'], 'risk_information.py'),
    ('−2.48', signed, AC, 'lower end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 0], 'risk_information.py'),
    ('+1.76', signed, AC, 'upper end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 1], 'risk_information.py'),
    ('2.24', plain, C, 'recent errors (36 months) minus distribution, points of the harvest price', RP, ['pr36 - recal', 'mean', 'mean'], 'risk_pair.py'),
    ('78', share, AC, 'percent of this difference that comes from two sales of 2025 (abstract, in words: largely because of two sales)', AD, ['2025', 'share_of_net_mean'], 'decision_accounting.py'),
    ('42', count, AC, 'U.S. harvests, 1984 to 2025, in the registered test', US, PR + ['n'], 'us_test.py'),
    ('−0.04', signed, AC, 'registered test: recent errors minus distribution, points of the harvest price', US, PR + ['mean'], 'us_test.py'),
    ('−0.49', signed, AC, 'lower end of its combined 90 percent interval (above −1: not worse by more than one point)', US, PR + ['wide90', 0], 'us_test.py'),
    ('+0.41', signed, AC, 'upper end of its combined 90 percent interval (below +1: equivalent within one point)', US, PR + ['wide90', 1], 'us_test.py'),
    ('−0.01', signed, AC, 'registered test: distribution minus median (in words: equivalent within one point)', US, S1 + ['mean'], 'us_test.py'),
    ('−0.35', signed, AC, 'lower end of its combined 90 percent interval', US, S1 + ['wide90', 0], 'us_test.py'),
    ('+0.31', signed, AC, 'upper end of its combined 90 percent interval', US, S1 + ['wide90', 1], 'us_test.py'),
    ('33', pct, AC, 'percent of U.S. state-seasons in which recent errors and distribution chose different months, with the weights of the test', GN, ['comparisons', 'R - D', 'states, crops, harvests', 'weighted_share_changed_pct'], 'us_gross_net.py'),
    ('−1.8', signed1, C, 'the same difference in single states, mean over up to 42 harvests: the lowest of the 43 state series', CA, ['comparisons', 'R - D', 'places', 'net', 'min'], 'us_carry.py'),
    ('+2.0', signed1, C, 'the highest', CA, ['comparisons', 'R - D', 'places', 'net', 'max'], 'us_carry.py'),
    ('49', pct, C, 'percent of U.S. sales below the reference price, safety-first rule, median (abstract, in words: the distribution made them rarer)', US, T4 + ['SF|base|median', 'below_reference_pct'], 'us_test.py'),
    ('42', pct, C, 'the same with the distribution', US, T4 + ['SF|base|recal', 'below_reference_pct'], 'us_test.py'),
    ('45', pct, C, 'the same with the distribution when all methods share one fallback', US, T4 + ['SF|common fallback|recal', 'below_reference_pct'], 'us_test.py'),
    ('11.5', one, AC, 'average shortfall over all U.S. sales, percent of the harvest price, median (in words: the effect on it depended on the rule)', UX, ['shortfall', 'base', 'ways', 'median', 'average'], 'us_extra.py'),
    ('12.2', one, AC, 'the same with the distribution and its own fallback', UX, ['shortfall', 'base', 'ways', 'recal', 'average'], 'us_extra.py'),
    ('11.3', one, AC, 'the same with the distribution and a shared fallback', UX, ['shortfall', 'common fallback', 'ways', 'recal', 'average'], 'us_extra.py'),
    ('9', count, C, 'sales below the cost of production in Pakistan, safety-first rule, median', SP, ['own', 'all', 'ways', 'median', 'below'], 'safety_proceeds.py'),
    ('2', count, C, 'the same with the distribution (and with the recent errors)', SP, ['own', 'all', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
    ('7', count, C, 'the same when all methods share one fallback', SP, ['shared', 'all', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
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
