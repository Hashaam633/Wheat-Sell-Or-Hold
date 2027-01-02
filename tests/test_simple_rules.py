"""Tests of the two simple rules for the farmer who avoids low prices (code/simple_rules.py, v1.38) on made-up prices."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import simple_rules as SR  # noqa: E402

FLAT = {k: [1.0] * (8 - k) for k in range(8)}                            # the median sees no change
RISE = {k: [1.0 + 0.1 * h for h in range(1, 9 - k)] for k in range(8)}    # the median always sees higher prices later


def worth(prices):
    return lambda ratio, k, h=0: prices[k] if ratio is None else prices[k] * ratio


def test_both_rules_sell_at_once_if_the_reference_is_reached():
    v = worth([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    assert SR.target(v, RISE, 0.9) == (1.0, 0) and SR.target(v, RISE, 0.9, forecast=False) == (1.0, 0) and SR.target(v, RISE, 1.0) == (1.0, 0)


def test_below_the_reference_one_rule_follows_the_median_and_the_other_waits():
    v = worth([1.0, 1.1, 1.2, 1.3, 0.9, 0.9, 0.9, 0.9, 0.8])
    assert SR.target(v, FLAT, 1.25) == (1.0, 0)                            # the median sees nothing better, so the farmer sells below the reference
    assert SR.target(v, RISE, 1.25) == (1.3, 3)                            # it sees higher prices, so he waits until the reference is reached
    assert SR.target(v, FLAT, 1.25, forecast=False) == (1.3, 3) and SR.target(v, FLAT, 2.0, forecast=False) == (0.8, 8)


def test_the_band_and_the_earlier_end():
    v = worth([1.0, 1.0, 1.5, 1.05, 1.0, 1.0, 1.0, 1.0, 1.6])
    assert SR.target(v, RISE, 0.95, band=0.02) == (1.6, 8)                 # never inside the band, and the median always waits
    assert SR.target(v, RISE, 1.04, band=0.10) == (1.05, 3)                # month 2 lies above the band, month 3 inside it
    assert SR.target(v, FLAT, 9.0, last=2, forecast=False) == (1.5, 2)


def test_one_number_for_each_harvest_gives_every_crop_the_same_weight():
    import pandas as pd
    X = pd.DataFrame({'season': [1, 1, 1, 2], 'group': ['a', 'a', 'b', 'b'], 'b': [1.0] * 4, 'V M': [0.5, 1.5, 0.5, 2.0]})
    assert SR.yearly(X, 'M', 'below').tolist() == [75.0, 0.0] and SR.yearly(X, 'M', 'shortfall').tolist() == [37.5, 0.0] and SR.yearly(X, 'M', 'revenue').tolist() == [-25.0, 100.0]
