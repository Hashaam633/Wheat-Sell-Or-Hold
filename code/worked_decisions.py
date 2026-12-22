"""
Added in v1.22: two decisions of the main comparison written out from beginning to end, in rupees per 40 kg, with plain arithmetic
that a co-author can repeat by hand (Multan 2024, when an early sale protected against a fall, and Multan 2025, when it missed a rise).

For the first month in which the recalibrated distribution and the median of the ensemble give different advice: what was known, the
forecast of every later month, what each way of giving advice expected from waiting, what it did, and what the sale brought in.
Everything is recomputed here with its own formulas and compared with the stored rows (results/risk_information_rows.csv.gz).
Output: results/worked_decisions.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import point_risk as PR
from paths import DERIVED, RESULTS

CASES = [('wfp_wheat_Multan', 2024), ('wfp_wheat_Multan', 2025)]
LOSS, FEE, SPREAD, GAMMA = 0.003, 0.003, 0.05, 2
LEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2); GRID = (np.arange(100) + 0.5) / 100
MONTHS = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']


def hundred(q):
    """19 quantiles -> 100 levels: straight lines between them and beyond the two outermost on each side."""
    q = np.sort(q); out = np.interp(GRID, LEVELS, q)
    lo, hi = GRID < LEVELS[0], GRID > LEVELS[-1]
    out[lo] = q[0] - (LEVELS[0] - GRID[lo]) * (q[1] - q[0]) / 0.05
    out[hi] = q[-1] + (GRID[hi] - LEVELS[-1]) * (q[-1] - q[-2]) / 0.05
    return out


def receipt(price, may, k, r):
    """What one 40 kg bag of May grain brings when it is sold k months after May at this price, after loss, storage fees and interest."""
    grain = (1 - LOSS) ** k; gross = price * grain; fees = FEE * may * k; net = gross - fees; value = net / (1 + r) ** (k / 12)
    return dict(grain_left_pct=100 * grain, gross=gross, storage_fees=fees, interest=net - value, net_value=value)


def main():
    D, price, pol = DV.load(); W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz').set_index(['way', 'unique_id', 'season'])
    MP = pd.read_csv(DERIVED + 'monthly_panel.csv').set_index('month'); E = PR.past_errors(); E = E[E.model == 'ens']; J = []
    for u, s in CASES:
        may = pd.Period(f'{s}-05', 'M'); P0 = price[(u, may)]; r = pol[may] + SPREAD
        q = {m: D[(D.model == m) & (D.unique_id == u)].set_index(['o', 'h'])[DV.QC] for m in ('ens', 'ens+R')}

        def draws(way, o, h):
            med = q['ens'].loc[(o, h)].to_numpy()[9]
            if way == 'median':
                return np.array([med])
            if way == 'recal':
                return hundred(q['ens+R'].loc[(o, h)].to_numpy())
            e = E[(E.h == h) & (E.t <= o) & (E.o > o - 36)].e.to_numpy()
            return hundred(med + np.quantile(e - np.median(e), LEVELS))

        def expected(way, k, wait):
            """Certainty equivalent (gamma 2) of the net value of selling `wait` months after month k, in rupees per 40 kg."""
            p = price[(u, may + k)] * np.exp(draws(way, may + k, wait))
            v = np.array([receipt(x, P0, k + wait, r)['net_value'] / P0 for x in p]); return P0 / np.mean(1 / np.maximum(v, 1e-6))

        def run(way):
            for k in range(8):
                now = receipt(price[(u, may + k)], P0, k, r)['net_value']; later = [expected(way, k, w) for w in range(1, 9 - k)]
                if now >= max(later):
                    return k
            return 8
        sold = {w: run(w) for w in ('median', 'recal', 'pr36')}
        for w, k in sold.items():
            v = receipt(price[(u, may + k)], P0, k, r)['net_value'] / P0
            assert k == W.loc[(w, u, s)].k_B and abs(v - W.loc[(w, u, s)].V_B) < 1e-6, (u, s, w)
        k = min(sold['median'], sold['recal']); o = may + k; now = receipt(price[(u, o)], P0, k, r)
        rows = []
        for w in range(1, 9 - k):
            z = q['ens+R'].loc[(o, w)].to_numpy(); p = price[(u, o)]
            rows.append(dict(month=MONTHS[k + w], median_price=p * np.exp(z[9]), low80=p * np.exp(z[1]), high80=p * np.exp(z[17]), actual_price=price[(u, o + w)], median_value=expected('median', k, w), distribution_value=expected('recal', k, w), recent_value=expected('pr36', k, w)))
        J.append(dict(market=u.split('_')[-1], season=s, may_price=P0, policy_rate_pct=100 * float(pol[may]), credit_rate_pct=100 * float(r), split_month=MONTHS[k], issued=str(o), local_price=price[(u, o)], local_price_month=str(o), world_price_rs=float(MP.world_hrw_rs40[str(o - 1)]), world_price_month=str(o - 1),
                      sell_now=now, later=rows, sales={w: dict(month=MONTHS[x], price=price[(u, may + x)], **receipt(price[(u, may + x)], P0, x, r)) for w, x in sold.items()}, distribution_minus_median_rs=receipt(price[(u, may + sold['recal'])], P0, sold['recal'], r)['net_value'] - receipt(price[(u, may + sold['median'])], P0, sold['median'], r)['net_value']))
    json.dump(J, open(RESULTS + 'worked_decisions.json', 'w'), indent=1)
    for c in J:
        print(f"\n{c['market']} {c['season']}: May price Rs{c['may_price']:.0f}, credit at {c['credit_rate_pct']:.1f}% a year; the advice splits in {c['split_month']}. Selling then brings Rs{c['sell_now']['net_value']:.0f}")
        print(pd.DataFrame(c['later']).round(0).to_string(index=False)); print({w: (v['month'], round(v['price']), round(v['net_value'])) for w, v in c['sales'].items()}, 'distribution - median Rs', round(c['distribution_minus_median_rs']))


if __name__ == '__main__':
    main()
