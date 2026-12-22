"""
Fixed settings of the outside test on U.S. winter wheat, corn and soybeans (registered before any U.S. price was downloaded).

The decision problem, the costs, the rules, the way forecasts become advice and the statistics are those of the paper
(code/decisions_v3.py, code/safety_first.py, code/point_risk.py, code/score_benchmark.py); this folder only supplies new data.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), 'code')
if CODE not in sys.path:
    sys.path.insert(0, CODE)

# ---- data: USDA NASS Quick Stats, prices received by farmers, SURVEY, STATE, MONTHLY
ITEMS = {'wheat': 'WHEAT, WINTER - PRICE RECEIVED, MEASURED IN $ / BU',
         'corn': 'CORN, GRAIN - PRICE RECEIVED, MEASURED IN $ / BU',
         'soybeans': 'SOYBEANS - PRICE RECEIVED, MEASURED IN $ / BU'}
CROPS = list(ITEMS)
FIRST, LAST = '1977-01', '2026-08'                                    # LAST = last sale month of the 2025 harvest (December + 8)
MIN_COVERAGE, MAX_GAP = 0.95, 3                                       # share of months with a price; longest run of missing months
MONTHS = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']

# Month in which the harvest usually ends: column "End" of USDA NASS (October 2010), Field Crops: Usual Planting and Harvesting
# Dates, Agricultural Handbook 628: winter wheat p. 34, corn for grain p. 9, soybeans p. 25. The farmer decides from this month on.
_W = {6: 'FLORIDA GEORGIA LOUISIANA',
      7: 'ALABAMA ARIZONA ARKANSAS CALIFORNIA COLORADO DELAWARE ILLINOIS INDIANA KANSAS KENTUCKY MARYLAND MISSISSIPPI MISSOURI NEBRASKA '
         'NEW_JERSEY NEW_MEXICO NORTH_CAROLINA OHIO OKLAHOMA SOUTH_CAROLINA TENNESSEE TEXAS VIRGINIA',
      8: 'IOWA MICHIGAN MONTANA NEVADA NEW_YORK NORTH_DAKOTA OREGON PENNSYLVANIA SOUTH_DAKOTA UTAH WASHINGTON WEST_VIRGINIA WISCONSIN WYOMING',
      9: 'IDAHO MINNESOTA'}
_C = {9: 'LOUISIANA', 10: 'ALABAMA ARKANSAS FLORIDA GEORGIA MISSISSIPPI OKLAHOMA SOUTH_CAROLINA TENNESSEE',
      11: 'CALIFORNIA COLORADO DELAWARE IDAHO ILLINOIS INDIANA IOWA KANSAS KENTUCKY MARYLAND MINNESOTA NEBRASKA NEW_JERSEY NEW_MEXICO '
          'NEW_YORK NORTH_CAROLINA TEXAS VIRGINIA WASHINGTON WISCONSIN',
      12: 'ARIZONA MICHIGAN MISSOURI MONTANA NORTH_DAKOTA OHIO OREGON PENNSYLVANIA SOUTH_DAKOTA UTAH WEST_VIRGINIA WYOMING'}
_S = {10: 'IOWA LOUISIANA MINNESOTA',
      11: 'ARKANSAS DELAWARE ILLINOIS INDIANA KANSAS KENTUCKY MICHIGAN MISSISSIPPI MISSOURI NEBRASKA NEW_JERSEY NEW_YORK NORTH_DAKOTA OHIO '
          'PENNSYLVANIA SOUTH_DAKOTA TENNESSEE TEXAS WISCONSIN',
      12: 'ALABAMA FLORIDA GEORGIA MARYLAND NORTH_CAROLINA OKLAHOMA SOUTH_CAROLINA VIRGINIA WEST_VIRGINIA'}
HARVEST_END = {c: {s.replace('_', ' '): m for m, names in d.items() for s in names.split()} for c, d in (('wheat', _W), ('corn', _C), ('soybeans', _S))}

# ---- forecasts. Each crop is one panel. Models are refitted once a year, in the month before the first states of the crop finish
# their harvest, and forecasts are issued every month from prices up to that month.
FIRST_FIT_YEAR = 1980
ORIGIN_START = '1981-01'                                              # first forecasts, four years after the data start
SEASONS = (1984, 2025)                                                # scored harvest years; 1981-1983 are the warm-up
MODELS = ['snaive', 'm0', 'sarima', 'ets', 'msar', 'lgbm', 'qrf']     # the paper's models that need no world price, policy or GPU

# ---- decisions: the paper's base settings. For the paper's functions every month is relabeled so that a state's harvest-end month is
# called May (as in Pakistan): label = month - (harvest-end month - 5).
GAMMA_MAIN = 2
GAMMAS = [0, 1, 2, 4]
CREDIT_SPREAD = 0.05                                                  # on top of the federal funds rate in the harvest-end month
SF_ALPHA = 0.10
SF_YEARS = 5                                                          # reference price: mean harvest-month price of the 5 previous seasons
SCREEN_CATCH, SCREEN_TRAIN = 0.95, 10                                 # screening: share of past switches to flag; seasons before the first use

# ---- statistics
MARGIN = 1.0                                                          # percentage points of the harvest price: just below the lowest monthly
                                                                      # cost of waiting in the test (0.3 loss + 0.3 storage + 5/12 interest = 1.02)
SEED = 2026                                                           # models; paired_tests.py uses 99,999 random sign patterns, seed 2026
