"""
Step 1 of the U.S. test: turn the two downloaded files into the panel used by the forecasts and decisions.

Inputs  external_us/data/nass_prices_received*.csv  Quick Stats exports for the three data items of us_config.ITEMS (all states; one or
                                                    more files, because the site gives at most 50,000 rows at a time)
        external_us/data/fedfunds.csv               FRED series FEDFUNDS (monthly, percent), read by us_test.py
Outputs external_us/data/us_panel.csv        unique_id, crop, state, base (harvest-end month), ym, y ($/bu), imputed
        external_us/data/us_panel_info.json  coverage and eligibility of every state and crop (all listed, used or not)
Rules (fixed in advance)
  - a state enters a crop's panel if at least 95 percent of the months from FIRST to LAST have a price and no run of missing months,
    at the start and the end included, is longer than three;
  - a missing month carries the last published price forward, as in the Pakistani panel, so no later price enters; it is used only
    as model input, never as a scored origin, a target, a past error or a sale month (a state-season with a missing sale month is
    left out). A state's series starts at its first published month;
  - withheld values ("(D)", "(NA)", ...) count as missing; two different values for one state and month stop the program.
"""
import glob
import json
import os
import sys

import pandas as pd

from us_config import CROPS, FIRST, HARVEST_END, HERE, ITEMS, LAST, MAX_GAP, MIN_COVERAGE, MONTHS


def read_nass(folder):
    """(crop, state, month) -> price, from all Quick Stats exports in the folder."""
    files = sorted(glob.glob(os.path.join(folder, 'nass_prices_received*.csv')))
    d = pd.concat([pd.read_csv(f, dtype=str).rename(columns=str.strip) for f in files], ignore_index=True)
    d = d[(d['Program'] == 'SURVEY') & (d['Geo Level'] == 'STATE') & d['Data Item'].isin(ITEMS.values()) & d['Period'].isin(MONTHS)].copy()
    d['crop'] = d['Data Item'].map({v: k for k, v in ITEMS.items()})
    d['v'] = pd.to_numeric(d['Value'].str.replace(',', '').str.strip(), errors='coerce')
    d['ym'] = pd.PeriodIndex([f'{y}-{MONTHS.index(p) + 1:02d}' for y, p in zip(d['Year'], d['Period'])], freq='M')
    d = d.dropna(subset=['v'])
    n = d.groupby(['crop', 'State', 'ym']).v.nunique()
    assert (n == 1).all(), f'different values for the same state and month: {n[n > 1].head()}'
    return d.drop_duplicates(['crop', 'State', 'ym']).set_index(['crop', 'State', 'ym']).v.sort_index()


def main(folder=None):
    folder = folder or os.path.join(HERE, 'data')
    v = read_nass(folder)
    assert set(v.index.get_level_values(0)) == set(CROPS), 'a crop is missing from the downloaded files'
    months = pd.period_range(FIRST, LAST, freq='M')
    rows, info = [], {}
    for crop in CROPS:
        for st in sorted(v.loc[crop].index.get_level_values(0).unique()):
            s = v.loc[(crop, st)].reindex(months)
            obs = s.notna().to_numpy()
            run = longest = 0
            for ok in obs:
                run = 0 if ok else run + 1
                longest = max(longest, run)
            base = HARVEST_END[crop].get(st)
            good = bool(base and obs.mean() >= MIN_COVERAGE and longest <= MAX_GAP)
            info[f'{crop}|{st}'] = {'harvest_end_month': base, 'months': int(obs.sum()), 'coverage': round(float(obs.mean()), 4), 'longest_gap': int(longest), 'used': good}
            if not good:
                continue
            first = s.first_valid_index()
            for ym, y, o in zip(months, s.astype(float).ffill(), obs):
                if ym >= first:
                    rows.append((f'{crop}_' + st.lower().replace(' ', '_'), crop, st, base, str(ym), f'{y:.6f}', not o))
    P = pd.DataFrame(rows, columns=['unique_id', 'crop', 'state', 'base', 'ym', 'y', 'imputed'])
    P.to_csv(os.path.join(folder, 'us_panel.csv'), index=False)
    json.dump(info, open(os.path.join(folder, 'us_panel_info.json'), 'w'), indent=1)
    for c, d in P.groupby('crop', sort=False):
        print(f'{c}: {d.state.nunique()} states;', '; '.join(f"month {b}: {', '.join(sorted(x.state.unique()))}" for b, x in d.groupby('base')), f'; {int(d.imputed.sum())} of {len(d)} months carried forward')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
