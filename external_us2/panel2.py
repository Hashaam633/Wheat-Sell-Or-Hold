"""
Step 1 of the second test: from the downloaded files to the panel, with the registered program of the first test (external_us/us_panel.py) and the new settings.

Rules, fixed in advance. A state enters by the rule of the first test: a price in at least 95 percent of the months from January 1977 to August 2026 and no run of missing months longer than three.
A crop enters if at least three of its states do. If this leaves fewer than three crops, both limits are relaxed once, for all crops: 90 percent of the months and runs of at most six. The test is
run if at least two crops remain; otherwise this program stops, and we report that the test could not be run. The program looks at which months have a price, never at the prices.
Outputs: data/us_panel.csv, data/us_panel_info.json (every state, used or not), data/panel_rule.json (the rule that was used and the crops that enter)
"""
import json
import os
import sys

import pandas as pd

import settings
C = settings.install()
import us_panel  # noqa: E402  (the registered program)


def crops_that_enter(P):
    n = P.groupby('crop').state.nunique()
    return [c for c in C.CROPS if n.get(c, 0) >= settings.MIN_STATES]


def main(folder=None):
    folder = folder or os.path.join(settings.HERE, 'data')
    for coverage, gap in settings.RULES:
        us_panel.MIN_COVERAGE, us_panel.MAX_GAP = coverage, gap; us_panel.main(folder)
        P = pd.read_csv(os.path.join(folder, 'us_panel.csv'), dtype=str); keep = crops_that_enter(P)
        if len(keep) >= settings.MANY_CROPS:
            break
    run = len(keep) >= settings.MIN_CROPS; states = {c: sorted(P[P.crop == c].state.unique()) for c in C.CROPS}
    json.dump({'share of months': coverage, 'longest run of missing months': gap, 'crops that enter': keep if run else [], 'states that meet the rule': states, 'the test is run': run},
              open(os.path.join(folder, 'panel_rule.json'), 'w'), indent=1)
    if not run:
        sys.exit(f'The test is not run: only {len(keep)} crop(s) with at least {settings.MIN_STATES} states. We report this.')
    P[P.crop.isin(keep)].to_csv(os.path.join(folder, 'us_panel.csv'), index=False)
    print(f"rule used: {100 * coverage:.0f} percent of the months, runs of at most {gap}; crops that enter: {', '.join(f'{c} ({len(states[c])} states)' for c in keep)}")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
