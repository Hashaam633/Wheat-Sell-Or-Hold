"""
Writes external_us2/RESULT.md, the short report of the second registered U.S. test (step 4 of the order of work in PROTOCOL.md). Every number is read from results/second_test.json and from
the output of the second program (results/check2_output.txt). Written while the registered run was going on and before any result was known; not one of the 31 registered files.
Usage: python external_us2/result_note.py [folder with results/ and data/] [output file]
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = sys.argv[1] if len(sys.argv) > 1 else HERE; OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'RESULT.md')
RES, DATA = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data'); J = json.load(open(os.path.join(RES, 'second_test.json'))); R, D = J['registered'], J['described']
FIRST = {'step 1': '+0.39 (+0.19 to +0.61)', 'step 2': '−0.05 (−0.14 to +0.03)', 'T1': '+0.27 (+0.10 to +0.43)', 'T2': '+0.36 (+0.13 to +0.59)', 'T3': '+1.06 (+0.25 to +2.28)', 'T4': '+0.55 (−0.003 to +1.35)', 'T5': '–', 'T6': '–',
         'N - Y': '+0.08 (−0.23 to +0.63)', 'O - H': '+0.41 (+0.11 to +0.73)', 'O - D': '+0.07 (−0.09 to +0.22)'}                       # the first three crops, from Section 2 of the protocol
sg = lambda v, d=2: ('0.' + '0' * d if round(v, d) == 0 else f'{v:+.{d}f}').replace('-', '−')
iv = lambda c, d=2: f'{sg(c[0], d)} to {sg(c[1], d)}'
pv = lambda v: '< 0.0001' if v < 0.00005 else f'{v:.4f}' if v < 0.1 else f'{v:.2f}'
sha = lambda path: hashlib.sha256(open(path, 'rb').read()).hexdigest()
one = lambda d, start: next(v for k, v in d.items() if k.startswith(start))
name = lambda c: c.replace('_', ' ')
A, B = one(R, 'step 1'), one(R, 'step 2'); READ, P2 = R['reading'], R['p-values of the two steps']; CASE = READ['case']
SAY = {1: 'On four new crops, selling by the size of the risk again did better than selling half at harvest, and the shape of the distribution again added less than a quarter of a percent.',
       2: 'On four new crops, selling by the size of the risk again did better than selling half at harvest. What the shape adds stays open.',
       3: 'That selling by the size of the risk does better than selling half at harvest was not confirmed on new crops. It stays an exploratory result, and the abstract says so. We do not call the two farmers equal.',
       4: 'We withdraw the claim that selling by the size of the risk pays more than this simple hedge.'}[CASE].replace('four', {2: 'two', 3: 'three', 4: 'four'}[len(J['crops'])])
crops = '; '.join(f"{name(c)} {v['states']} ({v['state_seasons']})" for c, v in J['crops'].items()); left = {}
for r in J['left out']:
    left.setdefault(r['reason'], []).append(r['crop'])
why = '; '.join(f"{reason}: {len(v)} (" + ', '.join(f'{name(c)} {v.count(c)}' for c in sorted(set(v))) + ')' for reason, v in left.items()) or 'none'
loo = lambda s: f"{sg(s['leave_one_out']['min'])} to {sg(s['leave_one_out']['max'])}"
OT, PO = R['other tests'], R['other tests, p']; F3, X8 = R['fixed in advance, without a test'], R['the harvest of 2008']; KEY = {'N - Y': 'N - Y', 'O - H': 'O - H', 'O - D': 'O - D'}
T0 = os.path.join(RES, 'run_times.txt'); times = open(T0).read().strip().replace('\n', '; ') if os.path.exists(T0) else 'no times (trial)'; check = open(os.path.join(RES, 'check2_output.txt')).read() if os.path.exists(os.path.join(RES, 'check2_output.txt')) else ''
m = re.search(r'([\d,]+) sale values compared, (\d+) differ', check); second = f'A second program that shares no code with the first compared {m.group(1)} sale values; {m.group(2)} differ.' if m else 'The second program has not run yet.'
row = lambda *c: '| ' + ' | '.join(str(x) for x in c) + ' |'
T = [f"""# Result of the Second Registered U.S. Test: Sorghum, Barley, Oats and Spring Wheat

Report on the fourth addendum to the analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Grain Sell-or-Hold Decisions in Pakistan and the United States* (https://osf.io/4tmd9)

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan.

## 1. In short

Case {CASE} of Section 6: {READ['text']}. {SAY}

Step 1, sales in parts by the size of the risk against half at harvest: {sg(A['mean'])} percent of the harvest price (combined 90 percent interval {iv(A['wide90'])}). Step 2, the shape of the distribution: {sg(B['mean'])} ({iv(B['wide90'])}); reading: {READ['shape']}.

The result holds for these crops and harvests, for the selling rules, costs and weights of the protocol and for a farmer with risk aversion 4.

## 2. The two steps

| Item | Step 1: N − H | Step 2: D − N |
| --- | --- | --- |"""]
T += [row('Mean of the yearly numbers, percent of the harvest price', sg(A['mean'], 3), sg(B['mean'], 3)), row('First three crops, for comparison', FIRST['step 1'], FIRST['step 2']), row('90 percent interval, sign-flip test', iv(A['ci90'], 3), iv(B['ci90'], 3)),
      row('90 percent interval, studentized bootstrap', iv(A['boot_t90'], 3), iv(B['boot_t90'], 3)), row('Combined interval', iv(A['wide90'], 3), iv(B['wide90'], 3)),
      row('Larger of the two p-values', pv(one(P2, 'step 1')) + ' (above zero)', pv(one(P2, 'step 2')) + ' (within ±0.25)'), row('Harvests with a positive, a negative, no difference', f"{A['positive']}, {A['negative']}, {A['zero']}", f"{B['positive']}, {B['negative']}, {B['zero']}"),
      row('Range of the mean when one harvest is left out', loo(A), loo(B))]
T += [f"""
Harvests: {J['harvests']}. States and state-years by crop: {crops}. Left out: {why}. The number of state-years is not the number of independent observations.

## 3. The six other tests

They are corrected together by Holm's method and cannot change the reading above. T6: slope {R['T6, slope and correlation']['slope']:.2f}, correlation of the yearly numbers with those of the first three crops {R['T6, slope and correlation']['correlation']:.2f}; reading: {READ['T6']}.

| Test | New crops | First three crops | Larger p | Corrected p | Holds |
| --- | --- | --- | --- | --- | --- |"""]
T += [row(k, f"{sg(s['mean'])} ({iv(s['wide90'])})", FIRST[k[:2]], pv(PO['p'][k]), pv(PO['p, corrected (Holm)'][k]), 'yes' if PO['holds'][k] else 'no') for k, s in OT.items()]
T += ["""
## 4. The three comparisons without a test

| Comparison | New crops | First three crops | Reading fixed in advance |
| --- | --- | --- | --- |"""]
T += [row(k, f"{sg(s['mean'])} ({iv(s['wide90'])})", FIRST[k[:5]], READ[k[:5]]) for k, s in F3.items()]
T += [f"""
## 5. The harvest of 2008

Contribution of this harvest alone, average of the new crops, and whether the sign is the one that we had written down. The size of the risk that the forecasts showed at harvest, four months ahead, was {X8['size of the risk at harvest, four months ahead']['ratio']:.2f} times the usual size (first three crops: about 1.5). One harvest proves nothing.

| | Month of the sale | Sign as expected | A month earlier | Sign as expected |
| --- | --- | --- | --- | --- |"""]
a, b = X8['in the month of the sale'], X8['a month before the sale']; yes = lambda q: 'yes' if q else 'no'
T += [row(k, sg(a['all crops'][k]), yes(a['sign as expected'][k]), sg(b['all crops'][k]), yes(b['sign as expected'][k])) for k in a['sign as expected']]
T += [f"""
## 6. How the test was run

- Registered on OSF on December 31, 2026, between 11:31 and 11:32 (Pakistan time, UTC+5). The first price file was saved at 11:46.
- The registered programs ran once: {times} (UTC).
- {second}
- Departures from the protocol: see `LOG.md`.
- SHA-256: `results/second_test.json` {sha(os.path.join(RES, 'second_test.json'))}; `results/second_test_sales.csv.gz` {sha(os.path.join(RES, 'second_test_sales.csv.gz'))}.
- The downloads: """ + '; '.join(f'{name(c)} {sha(os.path.join(DATA, f"nass_prices_received_{c}.csv"))}' for c in ('sorghum', 'barley', 'oats', 'spring_wheat')) + '.\n']
open(OUT, 'w', encoding='utf8').write('\n'.join(T)); print('written', OUT, len('\n'.join(T).split()), 'words; case', CASE)
