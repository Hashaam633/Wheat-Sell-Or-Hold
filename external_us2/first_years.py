"""
The yearly numbers of the first three crops (winter wheat, corn, soybeans) that test T6 of the second test needs: the contribution of each harvest to the difference of the sure amounts at relative
risk aversion 4, decisions in the month of the sale. The farmers are those of the protocol (M, H, O, N, D, Z, Y). The line of 2008 is what the table on that harvest in the protocol shows. The numbers come from the stored exploratory sales of the paper (us_split_sales.csv.gz and
us_orders_sales.csv.gz in external_us/results) and were known before the second test was registered. Averages: the states of a crop, then the three crops. The columns with the name of a crop use this crop alone.
Output: external_us2/first_years.csv
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); G = 4


def contribution(u):
    c = (1 - 3 * u.mean()) ** (-1 / 3); return c + c ** G * (u - u.mean())       # u = (V^-3 - 1) / -3, so V = (1 - 3 u)^(-1/3)


def main():
    X = pd.read_csv(os.path.join(HERE, '..', 'external_us', 'results', 'us_split_sales.csv.gz')); X = X[(X.before == 0) & ((X.gamma == G) | (X.way == 'median'))]
    V = X.pivot(index=['season', 'group', 'place'], columns='way', values='V'); V['half'] = 0.5 + 0.5 * V['median']
    W = pd.read_csv(os.path.join(HERE, '..', 'external_us', 'results', 'us_orders_sales.csv.gz')); W = W[(W.before == 0) & (W.gamma == G)].pivot(index=['season', 'group', 'place'], columns='farmer', values='V')
    assert np.abs(W.N - V['own size']).max() < 1e-7; V = V.rename(columns={'median': 'M', 'half': 'H', 'own size': 'N', 'recal': 'D', 'size': 'Z'}).join(W[['O', 'Y']]); U = (V ** (1 - G) - 1) / (1 - G)
    crop = U.groupby(level=['season', 'group']).mean(); year = crop.groupby(level='season').mean(); C = {w: 100 * contribution(year[w]) for w in year}
    out = pd.DataFrame({f'{a} - {b}': C[a] - C[b] for a, b in ('NH', 'DN', 'HM', 'DM', 'OM', 'NO', 'OH', 'NY', 'OD', 'ZH', 'YH', 'DH')})
    for c in sorted(X.group.unique()):
        y = crop.xs(c, level='group'); out[f'N - H {c}'] = 100 * (contribution(y.N) - contribution(y.H))
    out.rename_axis('harvest').to_csv(os.path.join(HERE, 'first_years.csv'), float_format='%.10f'); print(out.mean().round(3).to_dict(), len(out), 'harvests'); return out


if __name__ == '__main__':
    main()
