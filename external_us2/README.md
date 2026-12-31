# Second outside test: U.S. sorghum, barley, oats and spring wheat

`PROTOCOL.md` is the plan. It was written, and the code below was finished and tried on made-up prices, before any price of these crops was opened. It was registered on December 31, 2026 (https://osf.io/4tmd9) and run once on the same day. **Result: case 3, step 1 does not hold** (`RESULT.md`; every step with its time in `LOG.md`). `run_us2.sh` stops until
`registration.txt` holds the OSF link. The registered files of the first test (`external_us/`) are used as they are and were not changed.

| File | What it does |
| --- | --- |
| `settings.py` | every setting that differs from the first test: data items, harvest months, the rule for states and crops, risk aversion 4, the margin of 0.25; puts them where the programs of the first test look for their settings |
| `panel2.py` | builds the state panels with `external_us/us_panel.py` and applies the rule for the crops |
| `forecast2.py` | the forecasts of the seven models with `external_us/us_forecast.py` |
| `second_test.py` | the farmers, their sales, the two registered steps, the six other tests, the three comparisons that were fixed in advance without a test, the harvest of 2008 next to the signs that we expected, and the descriptions; uses `external_us/us_test.py`, `code/utility_value.py`, `code/value_split.py`, `code/split_orders.py` and `code/paired_tests.py` |
| `first_years.py`, `first_years.csv` | the 42 yearly numbers of the first three crops that test T6, the table on 2008 in the protocol and the comparison of old and new crops need |
| `control.py` | the program of this test on the three crops of the first test: it must give the numbers that the paper already has |
| `check2.py` | a second program that shares no code with the first: from the downloads and the forecasts to every sale, the yearly numbers and the intervals |
| `made_up.py` | made-up data in the format of the downloads, for trying the programs |
| `planning.py` | the planning calculation of Section 8 (no price of the new crops) |
| `run_us2.sh` | the whole test in order, with checksums of inputs and outputs, the versions of the programs and the times of the run |
| `LOG.md` | every event with its date and time, and every departure from the protocol |
| `RESULT.md`, `result_note.py` | the result in the form that the protocol fixes, written by the program from the result files |
| `check_average.py` | after the run: the second program once more, from the stored average of the seven models, for copies that do not have the forecasts of the single models |
| `compare.py` | after the run: the first three crops next to the new ones, for a figure and a table of the paper |

**Data.** Four files, one for each crop: at https://quickstats.nass.usda.gov choose Program SURVEY, Sector CROPS, Group FIELD CROPS, the commodity, Category PRICE RECEIVED, the data item in `settings.ITEMS`,
Geographic Level STATE, all states, the years 1977 to 2026 and Period Type MONTHLY, then "Get Data" and "Spreadsheet". Names: `data/nass_prices_received_sorghum.csv`, `..._barley.csv`, `..._oats.csv`,
`..._spring_wheat.csv`. The interest rates are the file of the first test (`external_us/data/fedfunds.csv`); `run_us2.sh` copies it.

**The archive on OSF.** `OSF_Second_US_Test_Code_v3.zip` holds the programs named in the registration. `code/benchmark_local.py` reads three files of the Pakistani data when it is loaded
(`data/derived/colab_panel.csv`, `data/derived/monthly_panel.csv`, `data/compiled/support_prices.csv`) but the U.S. forecasts do not use them. They are in the repository of the paper.

**Trying the programs on made-up prices** (about half an hour):

```
python external_us2/made_up.py /tmp/us2/data 11
python external_us2/panel2.py /tmp/us2/data && python external_us2/forecast2.py /tmp/us2/data && python external_us2/second_test.py /tmp/us2/data && python external_us2/check2.py /tmp/us2/data
python -m pytest tests/test_us2.py
```
