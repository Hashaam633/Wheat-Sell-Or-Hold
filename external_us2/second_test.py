"""
Step 3 of the second test: from the forecasts to the sales, the two registered steps, the other comparisons and the descriptions.

What is taken over
  external_us/us_test.py (registered)   prices, ensemble of the seven models, recalibration, past errors
  code/utility_value.py, value_split.py, split_orders.py   the farmers, the sales in parts and the sure amounts of Section 7.3 of the paper, unchanged
  code/paired_tests.py (registered)     the sign-flip test of whole harvests, the studentized bootstrap over harvests, Holm's correction

The farmers. All have the same median forecast and relative risk aversion 4.
  M  follows the median with the whole crop, one sale                    H  sells half at harvest and follows the median with the other half
  O  knows the median and the size of the risk, a normal distribution with the variance of the recalibrated distribution, and sells the whole crop in one month
  N  knows the same as O and sells in parts                              Y  as N, with the usual size of the risk: the mean variance of the forecasts of all earlier harvests of the crop
  D  sells in parts and knows the recalibrated distribution              Z  as N, with the variance of the forecast's own errors of the last 36 months
A difference between two farmers is a difference of sure amounts in percent of the harvest price: the mean utility over the states of a crop, the crops and the harvests, turned back into the sure
amount with the same utility. Each harvest contributes c + c^4 (U - mean U); the tests and intervals use these 42 yearly contributions. The combined interval runs from the smaller lower end to the
larger upper end of two 90 percent intervals (sign-flip test, studentized bootstrap), and a p-value is the larger one of the two methods.

  STEP 1  N - H above zero: does a farmer who sells in parts by the size of the risk do better than one who sells half at harvest and knows nothing about it? It compares two strategies.
  STEP 2  read only if step 1 holds. D - N between -0.25 and +0.25: does the shape of the distribution add less than a quarter of a percent?
  OTHER   six tests, corrected together (Holm); they cannot change the reading of the two steps
  Fixed in advance and reported with their intervals, without a test, because a test would often fail even if the pattern of the first crops is true (N - Y, O - H) or would invite a claim that this study is not
  made for (O - D):  N - Y  the size of the risk today against its usual size;  O - H  one sale by the size of the risk, against half at harvest;  O - D  one sale by the size against the whole distribution in parts
  2008    the harvest of 2008 on its own, next to the signs that we wrote down before any price of these crops was opened (EXPECTED)
Everything else is described without a test and reported whatever it shows.
Which harvests enter: a state and year whose ten prices from the month before the harvest month to eight months after it were published, and whose forecasts all exist. If a crop has no state in a
harvest year, the number of that year is the average over the other crops.
Outputs: results/second_test.json, second_test_sales.csv.gz, second_test_years.csv, and the printed summary
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import settings
C = settings.install()
import paired_tests as PT  # noqa: E402
import us_test as UT  # noqa: E402  (the registered program)
import utility_value as UV  # noqa: E402
import split_orders as SO  # noqa: E402
import value_split as VS  # noqa: E402

G, MARGIN = settings.GAMMA, settings.SHAPE_MARGIN
STEPS = {'step 1, N - H: by the size of the risk, over half at harvest': ('N', 'H'), 'step 2, D - N: shape of the distribution': ('D', 'N')}
CASES = {1: 'both steps hold', 2: 'only step 1 holds', 3: 'step 1 does not hold', 4: 'selling half at harvest did better'}
FIXED = {'N - Y: the size of today against the usual size': ('N', 'Y'), 'O - H: one sale by the size of the risk, over half at harvest': ('O', 'H'), 'O - D: one sale by the size of the risk, against the whole distribution in parts': ('O', 'D')}
WORDS = {'N - Y': ('the size of today adds something', 'the size of today costs something', 'the two sizes cannot be told apart'), 'O - H': ('one sale did better than half at harvest', 'half at harvest did better than one sale', 'one sale and half at harvest cannot be told apart'),
         'O - D': ('one sale did better than the whole distribution', 'one sale did worse than the whole distribution', 'one sale and the whole distribution cannot be told apart')}
EXPECTED = {'N - H': 1, 'O - H': -1, 'Z - H': -1, 'Y - H': -1}                  # signs in the harvest of 2008, averaged over the crops, as in the first three crops (Section 7 of PROTOCOL.md)
PAIRS = ('HM', 'DM', 'OM', 'NO', 'OH', 'NY', 'OD', 'ZH', 'YH', 'DH')              # besides the two steps: columns of second_test_years.csv and of first_years.csv
LINES = {**VS.PARTS, 'the size, one sale, over the median': ('O', 'M'), 'then the share': ('N', 'O'), 'the size, one sale, over half at harvest': ('O', 'H'), 'size of today over the usual size': ('N', 'Y')}


class Study(UV.Study):
    """The arrays of code/utility_value.py. The weights allow for harvest years in which a crop has no state; if every crop is there every year they are those of the first test."""

    def __init__(self, index, R, r, q, s2, lag, lag_s2):
        self.index, self.R, self.r, self.s2, self.lag_s2, self.fixed = index.reset_index(drop=True), R, r, s2, lag_s2, np.zeros(len(r), int)
        self.q, self.lag = ({w: np.sort(z, axis=2) for w, z in x.items()} for x in (q, lag)); by = self.index.groupby(['group', 'season']).place
        self.years = np.sort(self.index.season.unique()); crops = self.index.groupby('season').group.nunique()
        self.w = 1 / (len(self.years) * self.index.season.map(crops).to_numpy() * by.transform('size').to_numpy()); assert abs(self.w.sum() - 1) < 1e-9
        self.now = np.column_stack([self.net(R[:, k], k) for k in range(9)]); self.at = np.searchsorted(self.years, self.index.season.to_numpy()); self.known = {}

    def some(self, keep):
        """The same for some of the rows."""
        i = np.where(keep)[0]; return Study(self.index.iloc[i], self.R[i], self.r[i], {w: z[i] for w, z in self.q.items()}, self.s2[i], {w: z[i] for w, z in self.lag.items()}, self.lag_s2[i])


def one_crop(N, E):
    """Prices, forecasts and the size of the recent errors for every state and harvest of a crop. E: the average of the seven models (us_test.ensemble)."""
    Q = UT.advice_quantiles(E, N); e = E[~E.masked & E.y.notna()]; month = lambda p: p.year * 12 + p.month - 1
    past = {h: (np.array([month(o) for o in d.o]), (d.y - d['q0.50']).to_numpy()) for h, d in e.groupby('h')}; memo = {}
    at = {w: {(u, month(l), h): z for u, l, h, z in zip(d.unique_id, d.lab, d.h, d[UT.QC].to_numpy())} for w, d in Q.items()}

    def size(o, h):                                                                 # variance of the errors whose outcome was known in month o, from forecasts of the last 36 months
        if (o, h) not in memo:
            a, x = past[h]; memo[o, h] = float(np.var(x[(a + h <= o) & (a > o - 36)], ddof=1))
        return memo[o, h]
    rows = []
    for u in N.states:
        for s in range(C.SEASONS[0], C.SEASONS[1] + 1):
            R, before = N.ratios(u, s), pd.Period(f'{s}-04', 'M'); t = 12 * s + 4; o = 12 * s + N.base[u] - 1      # t: May in the calendar of the paper; o: the harvest month itself
            if R is None or (u, before) not in N.price or (u, before) in N.missing:
                rows.append((u, s, 'a month without a published price')); continue
            keys, late = [(t + k, j - k) for k, j in UV.PAIR], [(t + k - 1, j - k + 1) for k, j in UV.LAGGED]
            if any((u, *x) not in at['raw'] for x in keys + late):
                rows.append((u, s, 'a forecast is missing')); continue
            rows.append((u, s, None, o, R, N.r[u, s], {w: [at[w][(u, *x)] for x in keys] for w in ('raw', 'recal', 'pr36')}, [size(o + a - t, h) for a, h in keys],
                         {w: [at[w][(u, *x)] for x in late] for w in ('raw', 'recal', 'pr36')}, [size(o + a - t, h) for a, h in late]))
    return rows, Q


def study(folder, crops, average):
    """average(N): the average of the seven models for one crop."""
    use, left, Qs, errors = [], [], {}, {}
    for c in crops:
        N = UT.Panel(folder, c); E = average(N); rows, Qs[c] = one_crop(N, E)
        left += [{'crop': c, 'state': x[0], 'season': x[1], 'reason': x[2]} for x in rows if x[2]]; use += [(c, *x) for x in rows if x[2] is None]
        errors[c] = E[~E.masked & E.y.notna() & (E.o >= pd.Period(f'{C.SEASONS[0]}-01', 'M'))].assign(e=lambda d: d.y - d['q0.50'])[['unique_id', 'o', 'h', 'e']]
        print(c, 'ready', flush=True)
    col = lambda i: [x[i] for x in use]; stack = lambda i, w: np.array([x[i][w] for x in use])
    S = Study(pd.DataFrame({'place': col(1), 'group': col(0), 'season': col(2), 'first': col(4)}), np.array(col(5)), np.array(col(6)), {w: stack(7, w) for w in ('raw', 'recal', 'pr36')}, np.array(col(8)),
              {w: stack(9, w) for w in ('raw', 'recal', 'pr36')}, np.array(col(10)))
    return S, left, Qs, errors


# ------------------------------------------------------------------------------------------------ the farmers
def farmers(S, g=G, before=False, sizes=()):
    """Value of the whole crop for each farmer, relative to a sale at harvest without a cost of waiting."""
    vm = (S.lagged if before else S.sales)('median', 2)[1]; V = {'M': vm, 'H': VS.HALF + (1 - VS.HALF) * vm}; T = {n: VS.in_parts(S, w, g, before) for w, n in VS.WAYS.items()}
    V |= {n: T[n][0] for n in 'ZND'}; V |= {'O': VS.in_parts(S, 'own size', g, before, lots=1)[0], 'Y': VS.in_parts(S, ('typical size', 1), g, before)[0]}
    V |= {f'N x {f:g}': VS.in_parts(S, ('own size', f), g, before)[0] for f in sizes}; return V, T


def yearly(S, a, b, g=G):
    """The 42 yearly contributions to the difference of the sure amounts, in percent of the harvest price."""
    return 100 * (VS.contributions(S.annual(UV.util(a, g)), g) - VS.contributions(S.annual(UV.util(b, g)), g))


def told(x, years, margin=None):
    return PT.describe(np.asarray(x), [int(y) for y in years], margin, both=True)


def case(size, shape, m=MARGIN):
    """Row of the table in Section 6 of PROTOCOL.md for the two combined intervals, unrounded. An end that is exactly 0 or +-m does not count as above or below that value."""
    (L1, U1), (L2, U2) = size, shape
    if L1 > 0:
        return 1 if L2 > -m and U2 < m else 2
    return 4 if U1 < 0 else 3


def shape_note(shape, m=MARGIN):
    """What the second interval says about the direction of the shape; written down next to cases 1 and 2."""
    L, U = shape; far = L >= m or U <= -m
    return ('the shape adds something' if L > 0 else 'the shape costs something' if U < 0 else 'direction of the shape open') + (', more than the margin' if far else '')


def direction(interval, words):
    """What a combined interval says about a comparison without a test: above zero, below zero, or neither."""
    return words[0] if interval[0] > 0 else words[1] if interval[1] < 0 else words[2]


def one_harvest(S, V, year=2008):
    """One harvest on its own: its contribution to the sure amounts, in percent of the harvest price, for all crops and for every crop alone; the signs written down before; and how large the risk in the
    forecasts was at harvest, four months ahead, next to the usual size (standard deviations, averaged over the states and the crops). No interval and no test."""
    out = {'harvest': year, 'crops': sorted(S.index[S.index.season == year].group.unique())}
    for time, W in V.items():
        d = {f'{a} - {b}': yearly(S, W[a], W[b]) for a, b in ('NH', 'OH', 'ZH', 'YH', 'DH', 'NY', 'NZ', 'HM')}; at = list(S.years).index(year); o = out[time] = {'all crops': {k: float(x[at]) for k, x in d.items()}, 'each crop': {}}
        o['sign as expected'] = {k: bool(np.sign(o['all crops'][k]) == s) for k, s in EXPECTED.items()}
        for c in out['crops']:
            keep = (S.index.group == c).to_numpy(); B = S.some(keep); i = list(B.years).index(year); o['each crop'][c] = {f'{a} - {b}': float(yearly(B, W[a][keep], W[b][keep])[i]) for a, b in ('NH', 'OH', 'ZH', 'YH')}
    pair = UV.PAIR.index((0, 4)); here = S.index.season == year; mean = lambda x: float(x[here].groupby(S.index.group[here]).mean().mean())
    today, usual = (mean(pd.Series(z[:, pair, 0])) for z in (VS.spread(S.q['recal']), VS.typical(S, False))); out['size of the risk at harvest, four months ahead'] = {'forecast': today, 'usual size': usual, 'ratio': today / usual}; return out


def beyond_first(x, old):
    """What is left of the yearly numbers x after the part that goes with the numbers of the first three crops in the same years: x - b old, with b the slope of a line through zero. If neither set of
    crops has an effect, the signs of whole years can be changed for both sets together, b stays as it is, and the sign-flip test stays exact."""
    b = float(x @ old / (old @ old)); return x - b * old, b


def first_years():
    """The yearly numbers of the first three crops (exploratory, known before the registration), written by first_years.py."""
    return pd.read_csv(os.path.join(settings.HERE, 'first_years.csv')).set_index('harvest')


# ------------------------------------------------------------------------------------------------ the registered comparisons
def registered(S, old):
    V, _ = farmers(S, sizes=settings.WRONG); L, _ = farmers(S, before=True); d = {k: yearly(S, V[a], V[b]) for k, (a, b) in STEPS.items()}; k1, k2 = STEPS
    J = {k1: told(d[k1], S.years), k2: told(d[k2], S.years, MARGIN)}; c = case(J[k1]['wide90'], J[k2]['wide90'])
    J['reading'] = {'case': c, 'text': CASES[c], 'shape': shape_note(J[k2]['wide90']) if c < 3 else 'not read, because step 1 does not hold'}
    e = J[k2]['p_both']; J['p-values of the two steps'] = {k1: J[k1]['p_both']['above_zero'], k2: max(e['above_minus_margin'], e['below_plus_margin'])}
    x = {'T1 the size of the risk, every decision a month earlier, N - H': yearly(S, L['N'], L['H']), 'T2 the size taken from past errors alone, Z - H': yearly(S, V['Z'], V['H']),
         'T3 the whole gain over the median, D - M': yearly(S, V['D'], V['M']), 'T4 the right size against half of it': yearly(S, V['N'], V['N x 0.5'])}
    years = {k: S.years for k in x}; two = S.index.group.isin(['barley', 'oats']).to_numpy()
    if two.any():
        B = S.some(two); W, _ = farmers(B); k = 'T5 the size of the risk, barley and oats alone, N - H'; x[k], years[k] = yearly(B, W['N'], W['H']), B.years
    else:
        J['T5'] = 'not possible: neither barley nor oats entered'
    k = 'T6 the size of the risk, beyond what goes with the first three crops in the same years'; x[k], slope = beyond_first(d[k1], old['N - H'].reindex(S.years).to_numpy()); years[k] = S.years
    O = J['other tests'] = {k: told(v, years[k]) for k, v in x.items()}; p = {k: o['p_both']['above_zero'] for k, o in O.items()}; h = PT.holm(p); J['other tests, p'] = {'p': p, 'p, corrected (Holm)': h, 'holds': {k: bool(v <= 0.05) for k, v in h.items()}}
    J['reading']['T6'] = 'not read, because step 1 does not hold' if c > 2 else 'T6 holds' if h[k] <= 0.05 else 'T6 does not hold: the confirmation may partly be the same good years seen again'
    J['fixed in advance, without a test'] = {name: told(yearly(S, V[a], V[b]), S.years) for name, (a, b) in FIXED.items()}; J['reading'] |= {name[:5]: direction(o['wide90'], WORDS[name[:5]]) for name, o in J['fixed in advance, without a test'].items()}
    J['the harvest of 2008'] = one_harvest(S, {'in the month of the sale': V, 'a month before the sale': L})
    J['T6, slope and correlation'] = {'slope': slope, 'correlation': float(np.corrcoef(d[k1], old['N - H'].reindex(S.years))[0, 1])}
    return J, V, L, pd.DataFrame({'harvest': S.years, 'N - H': d[k1], 'D - N': d[k2], **{f'{a} - {b}': yearly(S, V[a], V[b]) for a, b in PAIRS}})


# ------------------------------------------------------------------------------------------------ descriptions
def described(S, Qs, errors, V):
    line = lambda a, b, g=G, T=S: VS.compare(T, a, b, g, True)['sure']; J = {'split': {}, 'over half at harvest, with and without 2008': {}, 'over a sale at harvest': {}, 'habits': {}}
    for time in ('in the month of the sale', 'a month before the sale'):
        before = time != 'in the month of the sale'; P = J['split'][time] = {}; Q = J['over half at harvest, with and without 2008'][time] = {}; O = J['over a sale at harvest'][time] = {}; A = J['habits'][time] = {}
        for g in VS.GAMMAS:
            W, T = farmers(S, g, before); one = np.ones(len(S.r)); P[str(g)] = {lab: line(W[a], W[b], g) for lab, (a, b) in VS.PARTS.items()}; O[str(g)] = {n: line(W[n], one, g) for n in 'MHOYZND'}
            Q[str(g)] = {f'{a} - {b}': {k: v for k, v in SO.pair(S, W[a], W[b], g, True).items() if k != 'utility'} for a, b in ('NH', 'DH', 'OH', 'ZH', 'YH', 'OD')}
            A[str(g)] = {n: {'sales a season': float((S.w * T[n][1]).sum()), 'share sold in the harvest month, percent': 100 * float((S.w * T[n][2]).sum()), 'months stored': float((S.w * T[n][3]).sum())} for n in 'ZND'}
    late = S.index.season.to_numpy() >= 2005; parts = {'harvests 1984 to 2004': ~late, 'harvests 2005 to 2025': late, **{c: (S.index.group == c).to_numpy() for c in sorted(S.index.group.unique())}}; J['parts of the data'] = {}
    for name, keep in parts.items():
        B = S.some(keep); W, _ = farmers(B); J['parts of the data'][name] = {'harvests': len(B.years), 'state-seasons': len(B.r), **{lab: line(W[a], W[b], G, B) for lab, (a, b) in LINES.items()}}
    J['both orders, right and wrong sizes, usual size'] = SO.analyse(S, True)[0]       # with and without the harvest of 2008, and with the sure amounts computed again in every sample
    J['another size of the risk, over H'] = {str(f): line(VS.in_parts(S, ('own size', f), G)[0] if f else V['M'], V['H']) for f in VS.FACTORS}
    share = VS.best_share(S, V['M'], G); fixed = 1 - share + share * V['M']; J['best fixed share on the median\'s advice, with hindsight'] = {'share': share, **{f'{n} over it': line(V[n], fixed) for n in 'HOYZND'}}
    J['average revenue and its swing'] = VS.swing(S, {k: V[k] for k in 'MHOYZND'}, True)
    k = {w: S.sales(w, 2) for w in ('median', 'recal', 'pr36')}; money = lambda a, b: UV.line(S.annual(100 * (k[a][1] - k[b][1])), S.years, True)
    J['first test on the new crops: average revenue, one sale, risk aversion 2'] = {'recent errors - distribution': money('pr36', 'recal'), 'distribution - median': money('recal', 'median'), 'recent errors - median': money('pr36', 'median'),
                                                                                  'sales in the same month, recent errors and distribution': int((k['pr36'][0] == k['recal'][0]).sum())}
    J['forecast scores'] = {w: v for w, v in UT.scores(Qs).items() if w in ('raw', 'recal', 'pr', 'pr36')}
    var = {h: float(np.mean([np.var(d[d.h == h].e, ddof=1) for d in errors.values()])) for h in range(1, 9)}; J['risk as interest'] = VS.interest(S, var)
    return J


def main(folder=None, crops=None):
    folder = folder or os.path.join(settings.HERE, 'data'); out = os.path.join(os.path.dirname(folder), 'results') if os.path.basename(folder) == 'data' else folder
    crops = crops or json.load(open(os.path.join(folder, 'panel_rule.json')))['crops that enter']; kept = []

    def average(N):
        E = UT.ensemble(UT.load_forecasts(out, N)); kept.append(E[['unique_id', 'o', 'h'] + UT.QC]); return E
    S, left, Qs, errors = study(folder, crops, average); old = first_years(); pd.concat(kept).to_csv(os.path.join(out, 'ensemble.csv.xz'), index=False, float_format='%.6f')
    n = S.index.groupby('group').agg(states=('place', 'nunique'), state_seasons=('place', 'size'), harvests=('season', 'nunique'))
    J = {'harvests': len(S.years), 'state-seasons': len(S.r), 'crops': n.to_dict('index'), 'left out': left, 'crops in each harvest': {str(y): int(c) for y, c in S.index.groupby('season').group.nunique().items()}}
    J['registered'], V, L, Y = registered(S, old); show_registered(J)                 # printed before anything else is computed
    json.dump(J, open(os.path.join(out, 'second_test.json'), 'w'), indent=1)
    J['described'] = described(S, Qs, errors, V); k = len(J['crops']); W = yearly_by_crop(S, V)
    J['described']['first and new crops together, every crop with the same weight'] = {p: UV.line((3 * old[p].reindex(S.years).to_numpy() + k * Y[p].to_numpy()) / (3 + k), S.years, True) for p in Y.columns if p != 'harvest'}
    Y = Y.merge(W, on='harvest', how='left')
    J['described']['correlation of the yearly numbers N - H'] = {'new crops, among each other': W.set_index('harvest').corr().round(6).to_dict(), 'each new crop with each of the first crops': {a: {b: float(W.set_index('harvest')[a].corr(old[b])) for b in old.columns if b.startswith('N - H')} for a in W.columns if a != 'harvest'}}
    Y.to_csv(os.path.join(out, 'second_test_years.csv'), index=False, float_format='%.10f')
    rows = S.index.assign(**{f'V {k}': v for k, v in V.items()}, **{f'V {k}, a month earlier': v for k, v in L.items()}); rows.to_csv(os.path.join(out, 'second_test_sales.csv.gz'), index=False, float_format='%.8f', compression={'method': 'gzip', 'mtime': 0})
    json.dump(J, open(os.path.join(out, 'second_test.json'), 'w'), indent=1); show_described(J); return J


def yearly_by_crop(S, V):
    """The yearly numbers of step 1 (N - H) for every single crop, for the harvests that it has."""
    out = None
    for c in sorted(S.index.group.unique()):
        keep = (S.index.group == c).to_numpy(); B = S.some(keep); d = pd.DataFrame({'harvest': B.years, f'N - H {c}': yearly(B, V['N'][keep], V['H'][keep])}); out = d if out is None else out.merge(d, on='harvest', how='outer')
    return out.sort_values('harvest').reset_index(drop=True)


def text(o):
    lo, hi = o.get('wide90', o['ci90']); return f"{o['mean']:+.2f} ({lo:+.2f} to {hi:+.2f})"


def show_registered(J):
    R = J['registered']; k1, k2 = STEPS
    print(f"\n{J['harvests']} harvests, {J['state-seasons']} state-seasons; " + '; '.join(f"{c}: {v['states']} states, {v['state_seasons']} state-seasons, {v['harvests']} harvests" for c, v in J['crops'].items()))
    print(f"left out: {len(J['left out'])} state-seasons; harvests with fewer crops: {[y for y, n in J['crops in each harvest'].items() if n < len(J['crops'])]}")
    for k in (k1, k2):
        o = R[k]; print(f"{k}: {text(o)} percent of the harvest price; unrounded {o['wide90'][0]:+.4f} to {o['wide90'][1]:+.4f}; sign-flip {o['ci90'][0]:+.3f} to {o['ci90'][1]:+.3f}, bootstrap {o['boot_t90'][0]:+.3f} to {o['boot_t90'][1]:+.3f}; p {R['p-values of the two steps'][k]:.4f}; harvests +/-/0: {o['positive']}/{o['negative']}/{o['zero']}; without one harvest {o['leave_one_out']['min']:+.2f} to {o['leave_one_out']['max']:+.2f}")
    print(f"READING: case {R['reading']['case']}, {R['reading']['text']}; shape: {R['reading']['shape']}; T6: {R['reading']['T6']}")
    for k, o in R['other tests'].items():
        print(f"  {k}: {text(o)}; p {R['other tests, p']['p'][k]:.4f}, corrected {R['other tests, p']['p, corrected (Holm)'][k]:.4f}")
    print('  T6:', {k: round(v, 2) for k, v in R['T6, slope and correlation'].items()}); print('  fixed in advance, without a test:'); [print(f"    {k}: {text(o)}; {R['reading'][k[:5]]}") for k, o in R['fixed in advance, without a test'].items()]
    Z = R['the harvest of 2008']; print('  the harvest of 2008 on its own, no test:', {k: round(v, 2) for k, v in Z['size of the risk at harvest, four months ahead'].items()})
    for time in ('in the month of the sale', 'a month before the sale'):
        print(f'    {time}:', {k: round(v, 2) for k, v in Z[time]['all crops'].items()}, '| sign as expected:', Z[time]['sign as expected'], '| each crop:', {c: {k: round(v, 1) for k, v in o.items()} for c, o in Z[time]['each crop'].items()}, flush=True)


def show_described(J):
    D = J['described']
    for time, P in D['split'].items():
        for g, o in P.items():
            print(f'  {time}, risk aversion {g}: ' + ' | '.join(f'{k} {text(v)}' for k, v in o.items()))
        print(f'  {time}, over half at harvest, risk aversion 4, all harvests and without 2008:', {k: text(v['sure']) + (', ' + text(v['without 2008']) if 'without 2008' in v else '') for k, v in D['over half at harvest, with and without 2008'][time]['4'].items()})
        print(f'  {time}, over a sale at harvest, risk aversion 4:', {k: text(v) for k, v in D['over a sale at harvest'][time]['4'].items()})
    for name, o in D['parts of the data'].items():
        print(f"  {name} ({o['harvests']} harvests, {o['state-seasons']} state-seasons): " + ' | '.join(f'{k} {text(o[k])}' for k in LINES))
    SO.show(D['both orders, right and wrong sizes, usual size'])
    print('  another size of the risk, over H:', {k: text(v) for k, v in D['another size of the risk, over H'].items()})
    b = D['best fixed share on the median\'s advice, with hindsight']; print('  best fixed share with hindsight:', b['share'], {k: text(v) for k, v in b.items() if k != 'share'})
    print('  average revenue:', {k: (round(v['mean'], 2), round(v['sd'], 2)) for k, v in D['average revenue and its swing'].items()})
    print('  first test on the new crops:', {k: text(v) if isinstance(v, dict) else v for k, v in D['first test on the new crops: average revenue, one sale, risk aversion 2'].items()})
    print('  scores:', {w: {k: round(x, 2) for k, x in v.items()} for w, v in D['forecast scores'].items()}); print('  risk as interest:', {k: v for k, v in D['risk as interest'].items() if k != 'variance by months of waiting'})
    print('  first and new crops together:', {k: text(v) for k, v in D['first and new crops together, every crop with the same weight'].items()})
    print('  correlations of the yearly numbers N - H:', json.dumps(D['correlation of the yearly numbers N - H']['each new crop with each of the first crops']))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
