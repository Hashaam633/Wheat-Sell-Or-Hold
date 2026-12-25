# Outside test on U.S. wheat, corn and soybean prices

`PROTOCOL.md` is the plan. It was written, and the code below was finished and tested on made-up prices, before any U.S. price was
downloaded. Status: registered on December 25, 2026 (https://osf.io/wr69y, embargoed), run once on December 25 and 26, 2026 (see `LOG.md`). Result: the recent errors and the model distribution are equivalent within one point (case 1 of Section 6; -0.04 points, -0.49 to +0.41). `run_us.sh` stops until `registration.txt` holds the OSF link.

| File | What it does |
| --- | --- |
| `us_config.py` | every fixed setting: data items, harvest months, eligibility rule, models, costs, margin |
| `us_panel.py` | builds the state panels from the two downloaded files |
| `us_forecast.py` | forecasts of the seven price-only models, one crop at a time |
| `us_test.py` | advice, sales, the registered comparisons and the descriptive ones |
| `bridge_pakistan.py` | the same seven-model ensemble on the Pakistani data (run before the registration) |
| `us_power.py` | the planning calculation of Section 8 (uses no U.S. data) |
| `make_synthetic.py` | made-up data in the format of the two downloads, for testing |
| `run_us.sh` | the whole test in order, with checksums of inputs and outputs and the times of the run |
| `LOG.md` | when the protocol was registered, when the first price file was opened, when the test ran, and every departure from the protocol |

**Data.** `data/nass_prices_received_wheat.csv`, `..._corn.csv` and `..._soybeans.csv`, one file for each crop because the site gives at
most 50,000 rows at a time: at https://quickstats.nass.usda.gov choose Program SURVEY, Sector CROPS, Group FIELD CROPS, the commodity
(WHEAT, CORN or SOYBEANS), Category PRICE RECEIVED, the data item in `us_config.ITEMS`, Geographic Level STATE, all states, the years
1977 to 2026 and Period Type MONTHLY, then "Get Data" and "Spreadsheet". The columns used are Program, Year, Period, Geo Level, State,
Data Item and Value. `data/fedfunds.csv`: https://fred.stlouisfed.org/series/FEDFUNDS, "Download", CSV. Both sources are public.

**Test on made-up prices.**

```
python external_us/make_synthetic.py /tmp/us/data 1 4     # four states per crop
python external_us/us_panel.py /tmp/us/data && python external_us/us_forecast.py /tmp/us/data && python external_us/us_test.py /tmp/us/data
python -m pytest tests/test_us.py
```
