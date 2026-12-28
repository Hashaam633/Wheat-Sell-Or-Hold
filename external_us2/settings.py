"""
Fixed settings of the second outside test: U.S. grain sorghum, barley, oats and spring wheat (written before any price of these crops was opened).

The programs of the first test (external_us/us_panel.py, us_forecast.py and us_test.py, registered at https://osf.io/wr69y) are used as they are. They read their settings from a module with the
name us_config. install() takes the settings of the first test, changes only what belongs to the new crops, and puts the result in that place. install('first') puts the old settings there
unchanged; control.py uses it to try the program of this test on the three crops of the first test.
"""
import importlib.util
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); FIRST_TEST = os.path.join(ROOT, 'external_us')
for _p in (FIRST_TEST, os.path.join(ROOT, 'code'), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---- data: USDA NASS Quick Stats, prices received by farmers, SURVEY, STATE, MONTHLY
ITEMS = {'sorghum': 'SORGHUM, GRAIN - PRICE RECEIVED, MEASURED IN $ / CWT',
         'barley': 'BARLEY - PRICE RECEIVED, MEASURED IN $ / BU',
         'oats': 'OATS - PRICE RECEIVED, MEASURED IN $ / BU',
         'spring_wheat': 'WHEAT, SPRING, (EXCL DURUM) - PRICE RECEIVED, MEASURED IN $ / BU'}
CROPS = list(ITEMS)

# Month in which the harvest usually ends: column "End" of USDA NASS (October 2010), Field Crops: Usual Planting and Harvesting Dates, Agricultural Handbook 628: sorghum for grain p. 23,
# barley p. 7, oats p. 17, spring wheat (excluding durum) p. 33. Barley and oats have one table for fall-sown and one for spring-sown grain; USDA publishes one price for both. A state that is in both
# tables gets the month of the fall-sown grain if the two months differ (California).
_G = {9: 'LOUISIANA', 10: 'ARKANSAS MISSISSIPPI', 11: 'COLORADO ILLINOIS KANSAS MISSOURI NEBRASKA SOUTH_DAKOTA', 12: 'ARIZONA GEORGIA NEW_MEXICO OKLAHOMA TEXAS'}
_B = {7: 'ARIZONA DELAWARE KANSAS MARYLAND NORTH_CAROLINA VIRGINIA', 8: 'CALIFORNIA MICHIGAN PENNSYLVANIA SOUTH_DAKOTA WISCONSIN',
      9: 'COLORADO IDAHO MAINE MINNESOTA MONTANA NEW_YORK NORTH_DAKOTA OREGON UTAH WASHINGTON WYOMING', 10: 'ALASKA'}
_O = {7: 'ALABAMA ARKANSAS GEORGIA NORTH_CAROLINA OKLAHOMA SOUTH_CAROLINA TEXAS VIRGINIA', 8: 'ILLINOIS INDIANA IOWA KANSAS MISSOURI NEBRASKA OHIO PENNSYLVANIA SOUTH_DAKOTA WISCONSIN',
      9: 'CALIFORNIA COLORADO IDAHO MICHIGAN MINNESOTA MONTANA NEW_YORK NORTH_DAKOTA OREGON UTAH WASHINGTON WYOMING', 10: 'ALASKA MAINE'}
_S = {8: 'SOUTH_DAKOTA', 9: 'COLORADO IDAHO MINNESOTA MONTANA NEVADA NORTH_DAKOTA OREGON UTAH WASHINGTON'}
HARVEST_END = {c: {s.replace('_', ' '): m for m, names in d.items() for s in names.split()} for c, d in (('sorghum', _G), ('barley', _B), ('oats', _O), ('spring_wheat', _S))}

# ---- which states and crops enter: share of the months with a price, longest run of missing months. The second pair is used only if the first leaves fewer than MANY_CROPS crops.
RULES = ((0.95, 3), (0.90, 6))                                        # the first pair is the rule of the first test
MIN_STATES = 3                                                        # states that a crop needs
MANY_CROPS, MIN_CROPS = 3, 2                                          # crops that the first rule should leave; crops without which the test is not run

# ---- the comparison: sales in parts and sure amounts, as in Section 7.3 of the paper (code/value_split.py)
GAMMA = 4                                                             # relative risk aversion of the two registered steps
SHAPE_MARGIN = 0.25                                                   # percent of the harvest price
WRONG = (0.5, 2)                                                      # half and twice the size of the risk


def install(which=None):
    """Puts the settings where the programs of the first test look for them, and returns them. Without a name: the settings already in place, or else those of the second test."""
    now = sys.modules.get('us_config')
    if now is not None:
        assert hasattr(now, 'WHICH') and which in (None, now.WHICH), 'the settings of the first test were loaded before; start a new process'
        return now
    which = which or 'second'; assert which in ('first', 'second')
    spec = importlib.util.spec_from_file_location('us_config_of_the_first_test', os.path.join(FIRST_TEST, 'us_config.py')); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    new = types.ModuleType('us_config'); new.__dict__.update({k: v for k, v in old.__dict__.items() if not k.startswith('_')}); new.WHICH = which
    if which == 'second':
        new.HERE, new.ITEMS, new.CROPS, new.HARVEST_END = HERE, ITEMS, CROPS, HARVEST_END
    sys.modules['us_config'] = new; return new
