"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.
Since v1.26 the list follows the new abstract and conclusion, with the registered U.S. test (external_us/).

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

RP, AD, SP, US = 'risk_pair.json', 'decision_accounting.json', 'safety_proceeds.json', 'external_us/results/us_results.json'
PR, S1, T4 = ['all crops', 'primary'], ['all crops', 'secondary', 'S1'], ['all crops', 'table4']
# (printed, format, where, what it is, file, path to the entry, script)
ROWS = [
    ('60', count, AC, 'market-seasons: five markets, 2013 to 2025 (Quetta from 2018)', RP, ['n_pairs'], 'risk_pair.py'),
    ('13', count, AC, 'harvests with a complete selling season', RP, ['pr36 - recal', 'mean', 'n'], 'risk_pair.py'),
    ('22', pct, AC, 'percent by which the recalibrated distribution scores better than its median alone, all 8,586 forecasts', 'matched_scores.json', ['all forecasts', 'ways', 'recal', 'below_median_pct'], 'matched_scores.py'),
    ('52', count, AC, 'market-seasons in which the distribution and the median sell in the same month', 'risk_information.json', ['rules', 'B', 'recal', 'same_month'], 'risk_information.py'),
    ('−0.36', signed, AC, 'planned test: distribution minus median, points of the harvest price', 'risk_information.json', ['rules', 'B', 'recal', 'ar_mean_pp'], 'risk_information.py'),
    ('−2.48', signed, AC, 'lower end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 0], 'risk_information.py'),
    ('+1.76', signed, AC, 'upper end of its 90 percent interval', 'risk_information.json', ['rules', 'B', 'recal', 'ar_ci90', 1], 'risk_information.py'),
    ('2.24', plain, A, 'recent errors (36 months) minus distribution, points of the harvest price', RP, ['pr36 - recal', 'mean', 'mean'], 'risk_pair.py'),
    ('78', share, AC, 'percent of this difference that comes from two sales of 2025 (abstract: "mostly through two sales")', AD, ['2025', 'share_of_net_mean'], 'decision_accounting.py'),
    ('42', count, AC, 'U.S. harvests, 1984 to 2025, in the registered test', US, PR + ['n'], 'us_test.py'),
    ('−0.04', signed, AC, 'registered test: recent errors minus distribution, points of the harvest price', US, PR + ['mean'], 'us_test.py'),
    ('−0.49', signed, AC, 'lower end of its combined 90 percent interval (above −1: not worse by more than one point)', US, PR + ['wide90', 0], 'us_test.py'),
    ('+0.41', signed, AC, 'upper end of its combined 90 percent interval (below +1: equivalent within one point)', US, PR + ['wide90', 1], 'us_test.py'),
    ('−0.01', signed, AC, 'registered test: distribution minus median (in words: equivalent within one point)', US, S1 + ['mean'], 'us_test.py'),
    ('−0.35', signed, AC, 'lower end of its combined 90 percent interval', US, S1 + ['wide90', 0], 'us_test.py'),
    ('+0.31', signed, AC, 'upper end of its combined 90 percent interval', US, S1 + ['wide90', 1], 'us_test.py'),
    ('49', pct, AC, 'percent of U.S. sales below the reference price, safety-first rule, median', US, T4 + ['SF|base|median', 'below_reference_pct'], 'us_test.py'),
    ('42', pct, AC, 'the same with the distribution', US, T4 + ['SF|base|recal', 'below_reference_pct'], 'us_test.py'),
    ('45', pct, AC, 'the same with the distribution when all methods share one fallback', US, T4 + ['SF|common fallback|recal', 'below_reference_pct'], 'us_test.py'),
    ('23.4', one, AC, 'distance of these sales below the reference, percent of the harvest price, median (in words: the remaining shortfalls became deeper)', US, T4 + ['SF|base|median', 'depth_when_below_pct'], 'us_test.py'),
    ('29.2', one, AC, 'the same with the distribution', US, T4 + ['SF|base|recal', 'depth_when_below_pct'], 'us_test.py'),
    ('24.9', one, AC, 'the same with the distribution and a shared fallback', US, T4 + ['SF|common fallback|recal', 'depth_when_below_pct'], 'us_test.py'),
    ('9', count, C, 'sales below the cost of production in Pakistan, safety-first rule, median', SP, ['own', 'all', 'ways', 'median', 'below'], 'safety_proceeds.py'),
    ('2', count, C, 'the same with the distribution (and with the recent errors)', SP, ['own', 'all', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
    ('7', count, C, 'the same when all methods share one fallback', SP, ['shared', 'all', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
    ('94', pct, C, "percent of the world-price model's gain over SARIMA that comes from two harvests (in words: nearly all)", 'world_price_checks.json', ['concentration', 'two_year_share_pct'], 'world_price_checks.py'),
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
