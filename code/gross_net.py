"""
Exploratory (added in v1.28; defined in docs/analysis_spec_v1.28.md, parts 5 and 7, before it was run): two ways of using a forecast can earn
the same on average because they give the same advice, or because gains and losses cancel. This separates the two.

d is the difference between the values of one sale under two ways of giving advice, in points of the harvest price. Averages use the weights
of the study: the markets of a harvest count equally, then the 13 harvests.
  how often     share of the sales in another month (plain count, and with the weights)
  how much      gross difference: weighted mean of |d| over all sales; the same for the changed sales only
  which way     weighted sum of the gains and of the losses; together they give the net difference that the paper reports
  where it cancels   |.| is taken after each step of averaging instead of before; what a step takes away has canceled in that step
                     (markets of a harvest, then harvests); what is left is the absolute value of the net difference
Comparisons: recalibrated distribution minus median treated as certain (D - M) and median plus recent errors minus distribution (R - D),
with the paper's eleven models and with the seven of the U.S. test; rule B, gamma 2, 60 market-seasons. Also with one harvest left out.
Part 7: the sign-flip interval of the paper next to circular block bootstrap intervals with blocks of one to four harvests.
Added in v1.29 (docs/analysis_spec_v1.29.md, part 4): 'perfect choice' = (gross - |net|) / 2, what an adviser would gain over the better of the
two ways if he knew in advance, sale by sale, which of them would earn more.
decompose() is also used by external_us/us_gross_net.py.
Output: results/gross_net.json, results/gross_net_rows.csv (one row per comparison and sale)
"""
import json

import numpy as np
import pandas as pd

import paired_tests as PT
from decision_accounting import city
from paths import RESULTS

TOL = 1e-6                  # points; sales in the same month differ by rounding only


def nested(x, order):
    """Average over the index levels one after the other, each with equal weights: states of a crop, then crops, then harvests."""
    for lev in order[:-1]:
        x = x.groupby(level=[n for n in x.index.names if n != lev]).mean()
    return float(x.mean())


def stages(d, order):
    """Weighted mean of |d| before any averaging, and after each step. The first is the gross difference, the last the absolute net difference."""
    out = [nested(d.abs(), order)]
    for i, lev in enumerate(order):
        rest = [n for n in d.index.names if n != lev]
        if rest:
            d = d.groupby(level=rest).mean(); out.append(nested(d.abs(), order[i + 1:]))
        else:
            out.append(abs(float(d.mean())))
    return out


def decompose(d, changed, order):
    """d, changed: Series over the sales with the same MultiIndex; order: index levels in the order of averaging, harvests last."""
    d = d.where(d.abs() > TOL, 0.0); assert (d[~changed] == 0).all()                       # the same month gives the same value
    s = stages(d, order); q = nested(changed.astype(float), order); net = nested(d, order); parts = [a - b for a, b in zip(s, s[1:])]
    assert min(parts) > -1e-9 and abs(s[-1] - abs(net)) < 1e-9 and abs(sum(parts) + abs(net) - s[0]) < 1e-9
    assert abs(nested(d.clip(lower=0), order) - max(net, 0) - (s[0] - abs(net)) / 2) < 1e-9                    # the better way every time, less the better fixed way
    return {'sales': len(d), 'changed': int(changed.sum()), 'better': int((d > 0).sum()), 'worse': int((d < 0).sum()), 'weighted_share_changed_pct': 100 * q,
            'gross': s[0], 'gross_when_changed': s[0] / q, 'plain_mean_when_changed': float(d[changed].abs().mean()), 'gains': nested(d.clip(lower=0), order),
            'losses': nested(d.clip(upper=0), order), 'net': net, 'perfect choice': (s[0] - abs(net)) / 2, 'stages': s, 'cancels': dict(zip(order, parts)),
            'share_pct': {**{k: 100 * v / s[0] for k, v in zip(order, parts)}, 'net': 100 * abs(net) / s[0]}}


def main():
    import deep_refits as DR
    import model_sets as MS
    import rebuild_ways as RW
    F, price, pol, _, rows = DR.stored(); J = {'comparisons': {}, 'intervals': {}, 'influence': {}}; T = []; order = ['unique_id', 'season']
    for lab, models in (('eleven', MS.ELEVEN), ('seven', list(MS.SEVEN))):
        X, V, K, _ = MS.sales(F, price, pol, rows, models); assert len(V) == 60
        if lab == 'eleven':
            RW.check(X)
        for name, (a, b) in (('D - M', (MS.D, MS.M)), ('R - D', (MS.R, MS.D))):
            key = f'{name}, {lab}'; d, ch = 100 * (V[a] - V[b]), K[a] != K[b]; o = decompose(d, ch, order); y = MS.annual(V, a, b); assert abs(y.mean() - o['net']) < 1e-9
            less = {}
            for s in y.index:
                keep = d.index.get_level_values(0) != s; p = decompose(d[keep], ch[keep], order); less[int(s)] = {'gross': p['gross'], 'net': p['net'], 'cancels_pct': 100 - p['share_pct']['net'], 'between_markets_pct': p['share_pct']['unique_id']}
            o['one harvest left out'] = less; J['comparisons'][key] = o
            J['influence'][key] = {'one': PT.leave_out(y.to_numpy(), list(y.index), 1), 'two': PT.leave_out(y.to_numpy(), list(y.index), 2)}
            J['intervals'][key] = {'mean': o['net'], 'sign flips': list(PT.ci(y.to_numpy())), **{f'blocks of {m}': list(PT.block_ci(y.to_numpy(), block=m, n=49999)) for m in (1, 2, 3, 4)}}
            w = 1 / (13 * d.groupby(level=0).transform('size')); z = d.where(d.abs() > TOL, 0.0)
            T.append(pd.DataFrame({'comparison': key, 'changed': ch, 'difference': z, 'contribution': z * w}).reset_index())
            two = z[z.index.get_level_values(0) == 2025]; two = two[two.index.get_level_values(1).map(city).isin(['Lahore', 'Multan'])]; c = float((two * w[two.index]).sum()); g = float((two.abs() * w[two.index]).sum())
            o['Lahore and Multan in 2025'] = {'contribution': c, 'share_of_net_pct': 100 * c / o['net'], 'share_of_gross_pct': 100 * g / o['gross']}
    T = pd.concat(T, ignore_index=True); T.insert(1, 'market', T.unique_id.map(city)); T.drop(columns='unique_id').to_csv(RESULTS + 'gross_net_rows.csv', index=False, float_format='%.6f')
    json.dump(J, open(RESULTS + 'gross_net.json', 'w'), indent=1)
    for k, o in J['comparisons'].items():
        l = o['one harvest left out'].values()
        print(f"{k:14s} changed {o['changed']}/60, weighted {o['weighted_share_changed_pct']:.2f}%  if changed {o['gross_when_changed']:.2f} (plain {o['plain_mean_when_changed']:.2f})  gross {o['gross']:.2f} = net {o['net']:+.2f}; gains {o['gains']:+.3f} losses {o['losses']:+.3f}; "
              f"cancels between markets {o['share_pct']['unique_id']:.1f}%, between harvests {o['share_pct']['season']:.1f}%, left {o['share_pct']['net']:.1f}%; one harvest out: cancels {min(x['cancels_pct'] for x in l):.1f} to {max(x['cancels_pct'] for x in l):.1f}%")
        print('   intervals', {a: ([round(v, 2) for v in b] if isinstance(b, list) else round(b, 2)) for a, b in J['intervals'][k].items()}, '| 2025 sales', {a: round(b, 1) for a, b in o['Lahore and Multan in 2025'].items()},
              '| left out', {a: (round(b['min'], 2), round(b['max'], 2), b['n_positive'], b['n']) for a, b in J['influence'][k].items()})


if __name__ == '__main__':
    main()
