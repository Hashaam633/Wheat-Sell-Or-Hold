"""
The second program (check2.py) once more, from the stored average of the seven models. The forecasts of the single models are too large for the repository, so a fresh copy has only their average, rounded to
six decimals. With the unrounded forecasts all sale values agree (results/check2.json, written right after the registered run). With the rounded average one of them falls on the other side of a tie: oats in
Wisconsin, harvest of 1986, the farmer who takes the size from past errors and decides a month before the sale. It enters no registered comparison. This program expects exactly that and stops if anything else
differs. Not one of the 31 registered files: written on December 31, 2026, after the registered run.
Usage: python external_us2/check_average.py      Output: results/check2_from_average.json
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import check2  # noqa: E402

TIE = "(('oats', 'oats_wisconsin', 1986), 'V Z, a month earlier')"

if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='us2_average_') as top:
        os.makedirs(os.path.join(top, 'results')); shutil.copytree(os.path.join(HERE, 'data'), os.path.join(top, 'data'))
        for f in ('second_test.json', 'second_test_sales.csv.gz', 'second_test_years.csv', 'ensemble.csv.xz'):
            shutil.copy(os.path.join(HERE, 'results', f), os.path.join(top, 'results', f))
        check2.main(os.path.join(top, 'data')); J = json.load(open(os.path.join(top, 'results', 'check2.json')))
    fine = J['source'] == 'stored average of the seven models' and J['examples'] == [TIE] and J['sales with another value'] == 1 and J['harvest of 2008, same signs'] and J['harvest of 2008, largest difference'] < 0.1 and all(v['same mean'] for v in J['comparisons'].values()) and J['reading'] == 3
    J['only the known tie differs'] = fine; json.dump(J, open(os.path.join(HERE, 'results', 'check2_from_average.json'), 'w'), indent=1)
    print('from the stored average:', J['sales with another value'], 'of', J['sales compared'], 'sales differs, the known tie; every registered comparison is the same' if fine else 'SOMETHING ELSE DIFFERS'); sys.exit(0 if fine else 1)
