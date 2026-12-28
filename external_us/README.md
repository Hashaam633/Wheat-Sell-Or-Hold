# Outside test on U.S. wheat, corn and soybean prices

`PROTOCOL.md` is the plan. It was written, and the code below was finished and tested on made-up prices, before any U.S. price was
downloaded. Status: registered on December 25, 2026 (https://osf.io/wr69y, embargoed), run once on December 25 and 26, 2026 (see `LOG.md`), written up in Section 7 and Section S29 of the paper (first in draft v1.26; Section 8 up to draft v1.28). Result: the recent errors and the model distribution are equivalent within one point (case 1 of Section 6; -0.04 points, -0.49 to +0.41); `RESULT.md` is the short report. `run_us.sh` stops until `registration.txt` holds the OSF link.

| File | What it does |
| --- | --- |
| `us_config.py` | every fixed setting: data items, harvest months, eligibility rule, models, costs, margin |
| `us_panel.py` | builds the state panels from the downloaded files |
| `us_forecast.py` | forecasts of the seven models, one crop at a time; here all seven use prices alone (in Pakistan LightGBM and the quantile forest have more inputs, see `LOG.md`, December 26, 20:23) |
| `us_test.py` | advice, sales, the registered comparisons and the descriptive ones |
| `bridge_pakistan.py` | the same seven-model ensemble on the Pakistani data (run before the registration) |
| `us_power.py` | the planning calculation of Section 8 (uses no U.S. data) |
| `make_synthetic.py` | made-up data in the format of the downloads, for testing |
| `run_us.sh` | the whole test in order, with checksums of inputs and outputs and the times of the run |
| `check_us.py` | a second program that shares no code with the registered one: from the downloads and the forecasts to every sale, the yearly numbers and both intervals. Not one of the 21 registered files; written before any result was known and extended afterwards (its header says how) |
| `us_extra.py` | descriptive numbers chosen after the result was known: how often the advice differs, the average shortfall of the safety-first rule, what the forecasts themselves earned |
| `us_edge.py` | the other reading of "the previous 36 months", with the forecasts issued exactly 36 months before counted as recent errors too; written after the result was known (defined in `docs/analysis_spec_v1.27.md`) |
| `us_years.py` | the 42 yearly numbers behind every estimate, from the stored sales with the standard library, compared with the registered output; other weights for the crops; the harvests of 2013 to 2025 beside the Pakistani ones (v1.28) |
| `us_gross_net.py` | how often two ways of advice sell in different months, how far apart the two sales then are, and where gains and losses cancel (v1.28, exploratory) |
| `us_burden.py` | the average loss below the reference price if every shortfall also carries a fixed burden (v1.28, exploratory) |
| `us_carry.py` | how far the results carry: months stored by each way and what a dearer month would change, a farmer's own price around the monthly average, all 43 state series, and the settings within one point (v1.29, described) |
| `us_utility.py` | every sale scored by the utility that chose it, for risk aversion 1 to 5, next to average revenue; one discount for risk instead of a distribution; a random shift of the forecast as a noise level; a rule with the option to decide again; the gains as sure amounts with samples of whole harvests; advice made for one risk aversion and valued with another (v1.30, exploratory; the protocol lists expected utility for risk aversion 2 as a description) |
| `us_split.py` | simpler strategies between the median and the distribution: half of the crop sold at harvest, and sales in parts by a normal distribution with the size of the risk but not its shape, in sure amounts, for risk aversion 1 to 5 and two times of decision; and further numbers of Section S42 of the supplement (v1.33, exploratory) |
| `us_orders.py` | the same in the other order, with one sale by the size of the risk; the size of the forecast directly against wrong sizes; today's size against the usual size in three definitions (v1.34, exploratory) |
| `check_trail.py`, `registered_checksums.txt` | compares the registered files, the downloads and the stored results with the checksums that were written down at each step, and the order of the times; a missing file is an error since v1.30; lists what a person has to check (v1.28) |
| `RESULT.md`, `us_result_note.py` | the short report of the test, and the program that writes it from the result files; the update of the registration on OSF carries the same numbers |
| `LOG.md` | when the protocol was registered, when the first price file was opened, when the test ran, and every departure from the protocol |

**Results** (`results/`). `us_results.json`: every comparison; `us_test_output.txt`: the same as text; `us_rows.csv.gz`: every sale (250,732 rows); `us_points.csv.gz`: the advice of every decision month; `us_ensemble.csv.xz`: the average forecast of the seven models; `check_us.json` and `check_us_from_ensemble.json`: the second program, from the forecasts of the seven models and from their stored average; `us_extra.json`; `us_edge.json` and `us_edge_rows.csv.gz` (the other reading of the window); `us_years.csv`, `us_years.json`, `us_gross_net.json`, `us_burden.json` and `evidence_trail.json` (v1.28); `us_carry.json` (v1.29); `us_utility.json` and `us_utility_sales.csv.gz` (v1.30); `us_split.json` and `us_split_sales.csv.gz` (v1.33); `us_orders.json` and `us_orders_sales.csv.gz` (v1.34); checksums and times of the run. The forecasts of the single models (138 MB) are not stored; `run_us.sh` makes them again in two to three hours. `run_all.sh` in the main folder runs only the programs that were added later (`us_extra.py`, `us_edge.py`, `us_years.py`, `us_gross_net.py`, `us_burden.py`, `us_carry.py`, `us_utility.py`, `us_split.py`, `us_orders.py`, `check_trail.py`) and `check_us.py`, from the stored files.

**From the downloads to Table 5** (Table 9 in draft v1.28)**.** The downloaded prices (`data/nass_*.csv`) and interest rates (`data/fedfunds.csv`) → `us_panel.py` → 43 state series (`data/us_panel.csv`) → `us_forecast.py` → forecasts of the seven models → `us_test.py` → every sale with its month, value and reference price (`results/us_rows.csv.gz`) → average over the states of a crop, then over the three crops → 42 yearly numbers for each comparison (`results/us_years.csv`, `us_years.py`) → their mean, the estimate in Table 5; the intervals and p-values come from the same 42 numbers (`code/paired_tests.py`).

**Checking the trail.** `python external_us/check_trail.py` ends with "everything fits" and exit code 0, or names what does not fit. Four things need a person: (a) the page https://osf.io/wr69y shows December 25, 2026, 8:38 PM (Pakistan time); (b) the two files downloaded from that page have the checksums that the script prints; (c) the three price files on the computer that downloaded them were saved after that time; (d) a new export from the site of the USDA gives the same prices.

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
