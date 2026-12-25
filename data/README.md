# Data

All data are public. Prices are converted to rupees per 40 kg, the unit used in Pakistan's wheat trade. Please cite the original sources (listed below and in the paper) when you use any of these files.

## `raw/`: source files included in this repository

| File | Source | License | Used for |
|---|---|---|---|
| `wfp_food_prices_pak.csv` | World Food Programme, *Pakistan: Food prices*, via the Humanitarian Data Exchange: https://data.humdata.org/dataset/wfp-food-prices-for-pakistan (downloaded November 2026) | Creative Commons Attribution for Intergovernmental Organisations (CC BY-IGO), as for WFP's food-price data on HDX | Primary panel: wheat grain prices in Lahore, Multan, Karachi, Peshawar and Quetta |
| `CMO-Historical-Data-Monthly.xlsx` | World Bank, *Commodity price data (The Pink Sheet), monthly historical prices*: https://www.worldbank.org/en/research/commodity-markets (version updated November 3, 2026) | CC BY 4.0 (World Bank open data) | US hard red winter wheat price |
| `USD_To_PKR_1992_kaggle.csv` | Baig, S. U. (2023). *Currency rate USD to PKR (Feb 1992 to Nov 2023)* (Version 1) [Data set]. Kaggle. https://www.kaggle.com/datasets/samiullahbaig/currency-rate-usd-to-pkr-feb-1992-to-nov-2023 | Apache 2.0 | Daily rupees per US dollar before July 2015. Version 1 (November 2023) covers February 1992 to November 2023; the dataset was later extended and retitled |

## Source files not included

The terms for redistributing these files could not be confirmed, so they are not stored here. The panels built from them are in `derived/`, so they are needed only to rebuild the panels (`REBUILD_PANELS=1 bash run_all.sh`). Download them into `raw/` under the names given. On December 23, 2026, the six panels in `derived/` were rebuilt from the files with the checksums below, and all six are identical to the stored ones. The web pages add new months and may replace a file, so a new download can have another checksum.

| Save as | Source | Used for |
|---|---|---|
| `Policy_Rate.csv` | State Bank of Pakistan, EasyData, policy rate series: https://easydata.sbp.org.pk | Cost of capital |
| `Exchange_Rates_-_PKR_US_.csv` | State Bank of Pakistan, EasyData, PKR per US dollar (daily): https://easydata.sbp.org.pk | Rupees per US dollar from July 2015 |
| `CpI-Urban-Groupwise-Cumulative-Indices.pdf`, `RPI-Gropwise-Cumulative-Indices.pdf`, `indices_and_growth_rates_historical-1.pdf` | Pakistan Bureau of Statistics, consumer price index tables: https://www.pbs.gov.pk/cpi | Real-terms check |
| `fao_fpma_pakistan_wheat_flour_retail.xlsx` | FAO GIEWS Food Price Monitoring and Analysis Tool: https://fpma.fao.org/giews/fpmat4/ — export Pakistan, retail, wheat (flour), PKR/kg for Lahore, Multan, Karachi, Peshawar and Quetta (columns `iso3_country_code`, `Date`, then one column per city named like `Pakistan, RETAIL, Lahore, Wheat (flour), PKR/Kg`) | Robustness panel |
| `ASP_for_Web_2024.pdf` | Ministry of National Food Security and Research, *Agricultural Statistics of Pakistan 2023–24*: https://mnfsr.gov.pk/SiteImage/Misc/files/ASP%20for%20Web%202024.pdf | Validation panel (Table 145, July 2006 to June 2024) |
| `ASP_2024-25_FINAL.pdf` | Ministry of National Food Security and Research, *Agricultural Statistics of Pakistan 2024–25*: https://mnfsr.gov.pk/SiteImage/Publication/ASP%202024-25%20FINAL.pdf | Validation panel (July 2024 to June 2025) |

### Checksums (SHA-256) of the source files we used

| File | SHA-256 |
|---|---|
| `wfp_food_prices_pak.csv` (included) | `0297b433b50e5642046a42e45d9c807b0510e45bef40ce7972116344c9bdef2a` |
| `CMO-Historical-Data-Monthly.xlsx` (included) | `3c8d9d8dbb48342fdbf24777c39a8ce8964cc2fd0958f72f6779e6e4ad99cde2` |
| `USD_To_PKR_1992_kaggle.csv` (included) | `4c68acb4677156886db83766815ecab47563fb5b7bddf4ea4e82d2d5fcddfba2` |
| `Policy_Rate.csv` | `f77c37e0f284d5ee8dba8ea1d4c6708c4532c14707133eb5a5233b0ce2750e01` |
| `Exchange_Rates_-_PKR_US_.csv` | `5457fda3c70eafed714e917ffd5290aba727f94515fe978d5953994de92c2d9e` |
| `CpI-Urban-Groupwise-Cumulative-Indices.pdf` | `8fc1b786356d064339058a14c3bd4ff8b5b3950cf06b1ca4590a0b95b7134cf7` |
| `RPI-Gropwise-Cumulative-Indices.pdf` | `7c19eefbd1adb089f1a212a15ea292518ced58629961e137b9d458482828563c` |
| `indices_and_growth_rates_historical-1.pdf` | `0b6ba1e88084e00075065ad01b7bbeae3c464fffee6b474d056e56f989343070` |
| `fao_fpma_pakistan_wheat_flour_retail.xlsx` | `b15a85461e3fc1627323e86f08b262c86dcd7b57c5bec190cc597cdd49a30404` |
| `ASP_for_Web_2024.pdf` | `70a8cf5627b5a97372bdbc9e2575e48818300366ac32181e5961dfb003ebb877` |
| `ASP_2024-25_FINAL.pdf` | `1b1e5b45484b44e5e2fd69836d690d52eccd3b616efa361e1b8afad5d3c1acad` |

## `compiled/`

| File | Contents |
|---|---|
| `wdi_official_fx_pak.csv` | Official annual average exchange rate, rupees per US dollar, 2006–2015: World Bank, World Development Indicators, indicator PA.NUS.FCRF (from the IMF's International Financial Statistics), CC BY 4.0; values copied from the WDI file (datahub.io copy) on December 6, 2026. Used only by `code/fx_check.py` to check the Kaggle series |
| `trade_policy_timeline.csv` | Dated government decisions on wheat imports and exports, 2007-2026 (export bans and permissions, export subsidies, import duties, private and government imports), each with the date it became public, the date it took effect, a source link and how far the date has been checked; compiled in December 2026 from news reports, State Bank circulars, USDA FAS GAIN reports, Global Trade Alert and the FAO policy archive (v2: checked by the co-authors in December 2026, with 11 decisions added; 2 rows lack only the exact day) | Facts compiled by the authors; each row cites its source | Input to the trade-aware M5 (exploratory, v1.15) |
| `support_prices.csv` | Wheat support price (rupees per 40 kg) in force at each harvest, 2006–2026, and whether Punjab procured. Compiled from the sources named in the `source` column (Agricultural Statistics of Pakistan, published studies and news reports; see Appendix Table E1 of the paper) |

## `derived/`: built by the scripts in `code/`

| File | Built by | Contents |
|---|---|---|
| `monthly_panel.csv` | `build_monthly_panel.py` | One row per month: WFP wheat prices, exchange rate (`fx_source` says SBP or Kaggle), world wheat prices, price indices, policy rate, world price in rupees per 40 kg and the world-parity gap |
| `cpi_urban_general.csv` | `build_monthly_panel.py` | Urban CPI, general index, as printed by PBS (2007-08 = 100 to June 2019, 2015-16 = 100 after) |
| `pbs_wholesale_wheat.csv` | `parse_pbs_wholesale.py` | Official monthly wholesale wheat prices, six markets, from Table 145 of the Agricultural Statistics of Pakistan. In the 2024–25 edition the 2024–25 row is about 2.5 times the earlier level although the header says rupees per 40 kg; it matches rupees per 100 kg, so it is divided by 2.5 (flagged in the `note` column; see Section S28 of the online supplement and `code/unit_check.py`, which compares the row with the WFP prices and repeats the main results without it) |
| `colab_panel.csv` | `build_colab_panel.py` | The 17 series used by the models (`unique_id`, `ds`, `y` in rupees per 40 kg): WFP grain (5 markets), official wholesale (6 markets), FAO flour (5 cities) and the Lahore–Multan average, which is used only in figures and as a training series |
| `panel_flags.csv` | `build_colab_panel.py` | Months filled forward over gaps of up to three months; these are never used as a forecast origin or target |
| `panel_series_info.csv` | `build_colab_panel.py` | Start, end and length of each series |

The data of the registered U.S. test are not here but in `external_us/data/`: monthly prices received by farmers from Quick Stats (National Agricultural Statistics Service, U.S. Department of Agriculture) and the federal funds rate (Federal Reserve, through FRED). `external_us/README.md` says how to download them again.

Series names starting with `pbs_whsl_` are the official wholesale prices (data from the provincial marketing departments and PBS, published in the Agricultural Statistics of Pakistan).
