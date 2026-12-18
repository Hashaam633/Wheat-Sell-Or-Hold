"""
Support-price floor of M5 for the 2027 season (second addendum to the analysis plan; registered before any 2027-season
price was published).

M5 caps the lower tail of its forecast at the support price, with a reach q (the share of the floor that holds;
benchmark_local.floor_for). For targets in the 2027 season (April 2027 - March 2028) the floor follows the dated policy
events in data/compiled/support_price_events_2027.csv, using only events public by the end of the origin month:
  type 'support_price'   a support or procurement price for the 2027 crop is announced or changed
                         -> F = its level, q = benchmark_local.UNCERTAIN_REACH (0.5), as for the 2026 season;
  type 'no_procurement'  the federal government or Punjab says it will not buy wheat from the 2027 crop, or that no
                         support price will be set -> no floor (as coded for December 2025 - January 2026);
the latest event before the origin decides. A statement that the government will buy wheat at the announced price does
not change the reach: procurement fell short of what was announced in 2024 and in 2026 (by July 2026 Punjab had bought
about 16 percent of its target for the 2026 crop). Events are added with the source and the date on which they became public,
by co-authors who read the source for the policy only, and are committed before the 2027-season prices are downloaded.

benchmark_local.floor_for gets one new branch, after the first addendum's 2026 evaluation has been run with the frozen
code:   if season_of(t) == 2027: return floor_2027.floor_2027(o, t)
The branch applies only to targets in the 2027 season, so the floor of every other target is unchanged.
"""
import numpy as np
import pandas as pd

from paths import COMPILED

EVENTS = COMPILED + 'support_price_events_2027.csv'
TYPES = {'support_price', 'no_procurement'}


def season_of(p):
    return p.year if p.month >= 4 else p.year - 1


def events(path=EVENTS):
    E = pd.read_csv(path)
    if not set(E.type) <= TYPES:
        raise ValueError(f'unknown event type: {set(E.type) - TYPES}')
    E['o'] = pd.PeriodIndex(E.origin_from, freq='M')
    return E.sort_values(['o', 'public_date']).reset_index(drop=True)


def floor_2027(o, t, E=None, reach=None):
    """Floor price F (Rs per 40 kg, NaN for none) and reach q that a forecaster at origin o applies to target month t."""
    if season_of(t) != 2027:
        raise ValueError('floor_2027 is only for targets in the 2027 season')
    if reach is None:
        import benchmark_local as BL
        reach = BL.UNCERTAIN_REACH
    E = events() if E is None else E
    F, q = np.nan, 0.0
    for _, e in E[E.o <= o].iterrows():
        if e.type == 'support_price':
            F, q = float(e.level_rs40kg), reach
        else:
            F, q = np.nan, 0.0
    return F, q
