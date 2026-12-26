"""
Writes external_us/RESULT.md, the short report of the registered U.S. test (step 4 of the order of work in PROTOCOL.md). Every number is
read from results/us_results.json and results/check_us.json; the numbers that were chosen after the result was known come from
results/us_extra.json and results/us_edge.json and are marked. Not one of the 21 registered files (added on December 26, 2026).
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__)); RES, DATA = os.path.join(HERE, 'results'), os.path.join(HERE, 'data')
J = json.load(open(os.path.join(RES, 'us_results.json'))); X = json.load(open(os.path.join(RES, 'us_extra.json'))); Z = json.load(open(os.path.join(RES, 'check_us.json')))
A = J['all crops']; P, S, H, T4, R = A['primary'], A['secondary'], {k[:2]: v for k, v in A['secondary']['p_holm'].items()}, A['table4'], A['robustness']
sg = lambda v, d=2: ('0.' + '0' * d if round(v, d) == 0 else f'{v:+.{d}f}').replace('-', '−')
iv = lambda c: f'{sg(c[0])} to {sg(c[1])}'
p4 = lambda v: f'{v:.4f}' if v < 0.1 else f'{v:.2f}'
sha = lambda path: hashlib.sha256(open(path, 'rb').read()).hexdigest()
left = {c: sum(r['crop'] == c for r in A['left_out']) for c in ('wheat', 'corn', 'soybeans')}
own, shared = 'SF|base|', 'SF|common fallback|'
Y = json.load(open(os.path.join(RES, 'us_edge.json'))); EDGE = 'with the month at the edge'; G = Y['main comparison']['36'][EDGE]                 # v1.27
assert P['verdict'].startswith('case 1') and Z['different'] == 0 and all(r['reason'] == 'a sale month without a published price' for r in A['left_out'])

TEXT = f"""# Result of the Registered Test on U.S. Wheat, Corn and Soybean Prices

Report on the third addendum to the analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Wheat Sell-or-Hold Decisions in Pakistan* (https://osf.io/wr69y)

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan. December 26, 2026.

## 1. In short

The simple method (the median forecast with the spread of its own recent errors) and the model’s distribution are equivalent within one point: {sg(P['mean'])} points of the harvest price, combined 90 percent interval {iv(P['wide90'])}. This is case 1 of Section 6 of the protocol; the direction is open. For this decision, an adviser with a median forecast and its recent errors gives up less than one point by not using the model distribution. The test was run once, and nothing departed from the protocol.

## 2. What was done, and when (Pakistan time, UTC+5)

- The protocol and the code were registered on December 25, 2026, at 20:38, and approved by email before 20:50.
- The first price file was saved at 21:30. The Quick Stats site refused the authors’ usual connection, so the three files were exported through a virtual private network (VPN). They are the site’s own exports. The interest rate was downloaded from FRED at 21:44.
- The test ran once, from 21:45 to 00:22 on December 26. No model failed to fit and no program stopped.
- A second program, which shares no code with the registered one and was written before any result was known, found the same month and value for all {Z['sales_compared']:,} sales that it compared.
- On December 26 the main numbers of this report were added to the registration as an update.
- The filed PDF is version 2c and the filed code archive version 2d. They differ only in the words of the protocol that say whether the code repository is public. The PDF counts as the registered text. The repository is private while the paper is under review and will be public when the paper is published.

## 3. The main test

| Item of Section 6 | Result |
| --- | --- |
| Harvest years, crops, states | {P['n']} years (1984 to 2025), 3 crops, {sum(A['states'].values())} state series ({A['states']['wheat']} wheat, {A['states']['corn']} corn, {A['states']['soybeans']} soybeans) |
| State-seasons used; left out | {A['state_seasons']:,}; {len(A['left_out'])} (wheat {left['wheat']}, corn {left['corn']}, soybeans {left['soybeans']}), all because a sale month has no published price |
| Mean and median of d (recent errors minus distribution) | {sg(P['mean'])} and {sg(P['median'])} points |
| Years with a positive, a negative, no difference | {P['positive']}, {P['negative']}, {P['zero']} |
| 90 percent interval, sign-flip test | {iv(P['ci90'])} |
| 90 percent interval, studentized bootstrap | {iv(P['boot_t90'])} |
| Combined interval; case | {iv(P['wide90'])}; case 1 |
| p-value: not worse by more than one point | {p4(P['p_both']['above_minus_margin'])} |
| p-value: equivalent within one point | {p4(max(P['p_both']['above_minus_margin'], P['p_both']['below_plus_margin']))} |
| p-value: recent errors earn more | {p4(P['p_both']['above_zero'])} |
| p-value: model distribution earns more | {p4(P['p_both']['below_zero'])} |
| Sales in the same month; recent errors earlier; later | {P['timing']['same']:,}; {P['timing']['recent_earlier']}; {P['timing']['recent_later']} |
| Range of the mean without one year; without two years | {sg(P['leave_one_out']['min'])} to {sg(P['leave_one_out']['max'])}; {sg(P['leave_two_out']['min'])} to {sg(P['leave_two_out']['max'])} |
| Largest extra cost at which the distribution breaks even | {sg(P['break_even_extra_cost']['points'])} points ({iv(P['break_even_extra_cost']['range'])}) |
| Departures from the protocol | None |

## 4. The four secondary tests (U1 to U4 in the paper)

| Test | Result (combined 90 percent interval) | p, corrected by Holm’s method |
| --- | --- | --- |
| S1. Distribution and median equivalent within one point | {sg(S['S1']['mean'])} ({iv(S['S1']['wide90'])}): yes | {p4(H['S1'])} |
| S2. Recent errors earn more than all past errors | {sg(S['S2']['mean'])} ({iv(S['S2']['wide90'])}): not shown | {p4(H['S2'])} |
| S3. Safety-first rule: fewer sales below the reference price with the distribution than with the median | {T4[own + 'median']['below_reference_pct']:.1f} against {T4[own + 'recal']['below_reference_pct']:.1f} percent, difference {sg(S['S3']['mean'])} ({iv(S['S3']['wide90'])}): yes | {p4(H['S3'])} |
| S4. The same with one shared fallback | {T4[shared + 'median']['below_reference_pct']:.1f} against {T4[shared + 'recal']['below_reference_pct']:.1f} percent, difference {sg(S['S4']['mean'])} ({iv(S['S4']['wide90'])}): yes | {p4(H['S4'])} |

## 5. Described without a test

Single crops: wheat {sg(J['wheat']['primary']['mean'])} ({iv(J['wheat']['primary']['wide90'])}), corn {sg(J['corn']['primary']['mean'])} ({iv(J['corn']['primary']['wide90'])}), soybeans {sg(J['soybeans']['primary']['mean'])} ({iv(J['soybeans']['primary']['wide90'])}). In all other settings that Section 7 of the protocol lists (expected utility, decisions one month earlier, doubled storage cost, γ of 0, 1 and 4, both halves of the period, errors of 24, 48 and 60 months and all errors, each of the seven models alone) the interval of the main difference includes zero. The online supplement of the paper gives every one of these results, with the states, the scores, the fixed selling month and the screen.

Added after the result was known: the safety-first rule makes shortfalls rarer, not smaller. With the rule’s own fallback the sales that still fell below the reference price missed it by {T4[own + 'recal']['depth_when_below_pct']:.1f} percent of the harvest price with the distribution and by {T4[own + 'median']['depth_when_below_pct']:.1f} with the median, and the average shortfall over all sales rose from {X['shortfall']['base']['ways']['median']['average']:.1f} to {X['shortfall']['base']['ways']['recal']['average']:.1f} percent. With the shared fallback it fell to {X['shortfall']['common fallback']['ways']['recal']['average']:.1f} percent.

The protocol’s words “the previous 36 months” can be read in two ways. The registered program counts forecasts issued at most 35 months before the decision. With those issued exactly 36 months before counted as well, the main difference is {sg(G['mean'])} points ({iv(G['wide90'])}), again case {G['case']}; {Y['sales in another month']['36']['state_seasons']} of {Y['sales in another month']['36']['of']:,} sales fall in another month, and for wheat alone the difference is {sg(Y['crops'][EDGE]['wheat']['mean'])} ({iv(Y['crops'][EDGE]['wheat']['wide90'])}).

## 6. Checksums (SHA-256)

""" + '\n'.join(f'- {os.path.relpath(f, HERE)}: {sha(f)}' for f in [os.path.join(DATA, n) for n in ('nass_prices_received_wheat.csv', 'nass_prices_received_corn.csv', 'nass_prices_received_soybeans.csv', 'fedfunds.csv')] + [os.path.join(RES, n) for n in ('us_results.json', 'us_rows.csv.gz')]) + '\n'

if __name__ == '__main__':
    open(os.path.join(HERE, 'RESULT.md'), 'w', encoding='utf8').write(TEXT); print('RESULT.md written,', len(TEXT.split()), 'words')
