"""
Step 2 of the second test: the forecasts, with the registered program of the first test (external_us/us_forecast.py) and the new settings. Seven models from past prices alone, 19 quantiles, one to
twelve months ahead, one refit a year; each crop is one panel. Finished pieces are kept in results/parts, so an interrupted run goes on from there with the same result.
Usage: python external_us2/forecast2.py [data folder]
"""
import json
import os
import sys

import settings
C = settings.install()
import us_forecast  # noqa: E402  (the registered program)


def main(folder=None):
    folder = folder or os.path.join(settings.HERE, 'data')
    us_forecast.main(folder, json.load(open(os.path.join(folder, 'panel_rule.json')))['crops that enter'])


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
