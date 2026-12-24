"""
Added in v1.24 (docs/analysis_spec_v1.24.md, part 5; no new analysis): where every number of the abstract and of the conclusion comes from.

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

RP, AD, SP = 'risk_pair.json', 'decision_accounting.json', 'safety_proceeds.json'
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
    ('−1.38', signed, A, 'lower end of its 90 percent interval', RP, ['pr36 - recal', 'mean', 'ci90', 0], 'risk_pair.py'),
    ('+6.00', signed, A, 'upper end of its 90 percent interval', RP, ['pr36 - recal', 'mean', 'ci90', 1], 'risk_pair.py'),
    ('78', share, AC, 'percent of this difference that comes from two sales of 2025 (abstract: "most of this")', AD, ['2025', 'share_of_net_mean'], 'decision_accounting.py'),
    ('−0.60', signed, AC, 'the same difference with errors of 24 months (abstract and conclusion in words: reversed)', AD, ['windows', 'pr24', 'mean'], 'decision_accounting.py'),
    ('+0.64', signed, AC, 'with errors of 48 months (abstract in words: shrank)', AD, ['windows', 'pr48', 'mean'], 'decision_accounting.py'),
    ('−0.27', signed, AC, 'with errors of 60 months (in words: reversed)', AD, ['windows', 'pr60', 'mean'], 'decision_accounting.py'),
    ('−0.71', signed, AC, 'with all past errors (in words: reversed)', AD, ['windows', 'pr', 'mean'], 'decision_accounting.py'),
    ('+1.75', signed, C, 'points that two sales of 2025 add to the difference of 2.24', 'threshold_trace.json', ['all 60 sales', '0 percent', 'R - D', 'from Lahore and Multan 2025'], 'threshold_trace.py'),
    ('+0.21', signed, C, 'the same if waiting must promise 1 percent more than selling (in words: a threshold of 1 percent removes most of it)', 'threshold_trace.json', ['all 60 sales', '1 percent', 'R - D', 'from Lahore and Multan 2025'], 'threshold_trace.py'),
    ('+1.61', signed, C, 'recent errors minus distribution with seven of the eleven models', 'model_sets.json', ['contrasts', 'seven', 'R - D', 'mean'], 'model_sets.py'),
    ('+15.01', signed, C, 'its largest harvest, 2022 (in words: with seven models the difference comes from other harvests)', 'model_sets.json', ['contrasts', 'seven', 'R - D', 'by_season', '2022'], 'model_sets.py'),
    ('−0.20', signed, C, 'its harvest of 2025, +22.76 with eleven models', 'model_sets.json', ['contrasts', 'seven', 'R - D', 'by_season', '2025'], 'model_sets.py'),
    ('9', count, AC, 'sales below the cost of production, safety-first rule, median', SP, ['own', 'all', 'ways', 'median', 'below'], 'safety_proceeds.py'),
    ('2', count, AC, 'the same with the distribution (and with the recent errors)', SP, ['own', 'all', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
    ('7', count, AC, 'the same when all methods share one fallback', SP, ['shared', 'all', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
    ('4', count, C, 'shared fallback, without 2025, median', SP, ['shared', 'without 2025', 'ways', 'median', 'below'], 'safety_proceeds.py'),
    ('3', count, C, 'shared fallback, without 2025, distribution', SP, ['shared', 'without 2025', 'ways', 'recal', 'below'], 'safety_proceeds.py'),
    ('94', pct, C, "percent of the world-price model's gain over SARIMA that comes from two harvests (in words: nearly all)", 'world_price_checks.json', ['concentration', 'two_year_share_pct'], 'world_price_checks.py'),
]


def entry(file, path):
    v = json.load(open(RESULTS + file))
    for p in path:
        v = v[p]
    return v


def main():
    out, bad = [], []
    for printed, form, where, what, file, path, script in ROWS:
        v = entry(file, path); shown = form(v); bad += [] if shown == printed else [(printed, shown, file, path)]
        out.append([printed, where, what, f'results/{file}', ' > '.join(map(str, path)), f'code/{script}', repr(v)])
    assert not bad, bad
    with open(OUT, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['printed', 'where', 'what', 'file', 'entry', 'script', 'unrounded']); w.writerows(out)
    print(len(out), 'numbers traced to', len({r[3] for r in out}), 'files; every one rounds to what is printed')


if __name__ == '__main__':
    main()
