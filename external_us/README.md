# Outside test on U.S. wheat, corn and soybean prices

`PROTOCOL.md` is the plan. It was written, and the code below was finished and tested on made-up prices, before any U.S. price was
downloaded. Status: registered on December 25, 2026 (https://osf.io/wr69y, embargoed), run once on December 25 and 26, 2026 (see `LOG.md`), written up in Section 8 and Section S29 of draft v1.26. Result: the recent errors and the model distribution are equivalent within one point (case 1 of Section 6; -0.04 points, -0.49 to +0.41); `RESULT.md` is the short report. `run_us.sh` stops until `registration.txt` holds the OSF link.

| File | What it does |
| --- | --- |
| `us_config.py` | every fixed setting: data items, harvest months, eligibility rule, models, costs, margin |
| `us_panel.py` | builds the state panels from the downloaded files |
| `us_forecast.py` | forecasts of the seven price-only models, one crop at a time |
| `us_test.py` | advice, sales, the registered comparisons and the descriptive ones |
| `bridge_pakistan.py` | the same seven-model ensemble on the Pakistani data (run before the registration) |
| `us_power.py` | the planning calculation of Section 8 (uses no U.S. data) |
| `make_synthetic.py` | made-up data in the format of the downloads, for testing |
| `run_us.sh` | the whole test in order, with checksums of inputs and outputs and the times of the run |
| `check_us.py` | a second program that shares no code with the registered one: from the downloads and the forecasts to every sale, the yearly numbers and both intervals. Not one of the 21 registered files; written before any result was known and extended afterwards (its header says how) |
| `us_extra.py` | descriptive numbers chosen after the result was known: how often the advice differs, the average shortfall of the safety-first rule, what the forecasts themselves earned |
| `us_edge.py` | the other reading of "the previous 36 months", with the forecasts issued exactly 36 months before counted as recent errors too; written after the result was known (defined in `docs/analysis_spec_v1.27.md`) |
| `RESULT.md`, `us_result_note.py` | the short report of the test, and the program that writes it from the result files; the update of the registration on OSF carries the same numbers |
| `LOG.md` | when the protocol was registered, when the first price file was opened, when the test ran, and every departure from the protocol |

**Results** (`results/`). `us_results.json`: every comparison; `us_test_output.txt`: the same as text; `us_rows.csv.gz`: every sale (250,732 rows); `us_points.csv.gz`: the advice of every decision month; `us_ensemble.csv.xz`: the average forecast of the seven models; `check_us.json` and `check_us_from_ensemble.json`: the second program, from the forecasts of the seven models and from their stored average; `us_extra.json`; `us_edge.json` and `us_edge_rows.csv.gz` (the other reading of the window); checksums and times of the run. The forecasts of the single models (138 MB) are not stored; `run_us.sh` makes them again in two to three hours. `run_all.sh` in the main folder runs only `us_extra.py`, `us_edge.py` and `check_us.py`, from the stored files.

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
