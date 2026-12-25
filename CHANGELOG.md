# Changelog of the paper drafts

"When Does Probabilistic Forecasting Pay? Evidence From Wheat Sell-or-Hold Decisions in Pakistan" (up to v1.20 the title ended "Across Policy Regimes")

Each entry gives the date printed on the draft. Section, table and figure numbers refer to the draft named in the entry. Corrections are also reported in the paper's table of deviations from the analysis plan (Table S5 of the online supplement in v1.21), with their effect on the numbers.

## v1.25 (December 25, 2026)

- Adds what the two co-author computers returned. No earlier result changed. Both checks were defined on December 23 in `docs/analysis_spec_v1.23.md` (parts 1 and 2), before they were run; `docs/analysis_spec_v1.25.md` lists what was added when the results were known.
- DeepAR and the transformer trained again (`gpu/retrain_deep_models.py`, evaluated by `code/deep_refits.py`): 15 runs on an NVIDIA RTX 4080 Laptop, five random starts each with the paper's settings, without the Lahore-Multan average, and with larger networks trained longer; 255 yearly refits, none failed. The 90 percent interval of H1 includes zero in all 15 runs (-3.14 to +0.78 points). The recent errors stay ahead of the distribution in all 15 (+1.15 to +5.05); the interval includes zero in 14 and lies just above it in one (+0.02 to +10.64). The safety-first rule leaves two sales below cost with either description of risk in every run, against 4 to 10 with the median, and 3 to 7 with the shared fallback.
- Added when these results were known: the recent errors minus the median alone, +1.30 to +3.57 points, positive in all 15 runs, with an interval that excludes zero in ten (in the paper's own run +1.87, -0.33 to +4.21); and the harvest of 2025. In every run the distribution sold in May 2025 in every market, while the median alone waited in Lahore in 12 of the 15 runs and in Multan in 14, so part of the lead of the recent errors in that year is the caution of the distribution. The runs share the harvests, most of the models and the window of 36 months, so they are not 15 confirmations.
- Larger networks trained longer score worse by themselves (DeepAR 0.133 to 0.149, transformer 0.144 to 0.159; with the paper's settings 0.128 to 0.140 and 0.123 to 0.134), although the ensemble scores slightly better with them. The settings of the plan stay.
- A second program (`code/second_chain_networks.py`) recomputes all 9,720 sale months of these runs and finds the same ones except in two cases that belong to one sale: the chance of a loss is exactly at the limit of 10 percent, and a forecast level lies less than 0.001 percent from the cost of production.
- The analysis of draft v1.22 on an Apple M1 (`docs/rerun_apple_m1/`, evaluated by `code/rerun_differences.py`): all 720 sale months of the six ways under the two rules are the same, and so are H1, the lead of the recent errors and their intervals. Of 52,546 numbers 39,816 are identical and 47,672 agree within 1 percent. All differences start with SARIMA, exponential smoothing and the Markov-switching model. The 22 entries on one side only come from a list of models (12) and from an exact tie between two harvests (10). Of 3,872 p-values 25 lie on the other side of 0.05, none of them from a planned test. New Table S17 shows the main results on three kinds of processor.
- Wording: Section S19 no longer says that M5's lead over SARIMA is significant for farmers with cash needs. The lead is positive in 15 of 16 scenarios on both computers, but seven of the 15 one-sided p-values below 0.05 (0.042 to 0.049) are 0.055 to 0.062 on the Mac. A co-author found this.
- Text: a new paragraph on both checks in Section 7.7 and three rows in Table 8; one sentence each in Sections 7.5, 9.1 and 10.1; new tables S17 and S33 to S35, so that the numbers of later supplement tables moved by one or four.
- Repository: a tie in one list of `code/guarantee_diagnostics.py` now always goes to the later harvest (two entries read 2017 instead of 2016, with the same value; nothing in the paper changes). `code/compare_run.py` pairs lists by model and writes every differing number to a file, for the run of the version that will be submitted. `code/theory_checks.py` adds M5 minus SARIMA and the scores for the older processor routines. `code/verify_numbers.py`: 2,459 checks, all match; 42 unit tests. A full run on a fresh copy, in one go and from one commit, took 74 minutes and rebuilt 188 files, all identical to the stored ones (`docs/run_manifest_v1.25.json`).
- Protocol of the U.S. test, not registered yet: one paragraph added to its Section 2, which lists what we know when registering, about what the Pakistani data showed after December 23. Its question, rules, models, margin and code are the same: the other 20 files that the registration lists did not change.
- Later on December 25: this repository is private until the paper is published. The paper's statement on data and code no longer calls it public.
- The U.S. test is registered: https://osf.io/wr69y (December 25, 2026, embargoed). The registered PDF is the version called v2c, which still calls this repository public.
- Size: main text about 13,000 words, 9 tables, 6 figures, 43 pages; the abstract has 150 words. The supplement has 60 tables, 6 figures and 89 pages.
- Not done: the U.S. test (waits for its filing on OSF), the Mac run of the version that will be submitted, the hand check by a co-author, three studies to be read in full, the Ministry's answer on the corrected row.

## v1.24 (December 25, 2026)

- Answers an outside review of v1.23. No earlier result changed. The new checks are exploratory; they were written down before they were run in `docs/analysis_spec_v1.24.md`. They are the last checks of the Pakistani sample before the submission, apart from the runs on the co-authors' computers and two model sets that wait for the registration of the U.S. test.
- Waiting thresholds sale by sale (`code/threshold_trace.py`): the two sales of 2025 that carry most of the lead of the recent errors over the distribution add 1.75 points without a threshold, 1.58, 0.85, 0.21 and -0.02 if waiting must promise more than 0.25, 0.5, 1 or 2 percent. The lead itself is +2.24, +2.86, +2.70, +1.65 and +0.47 points, with intervals that always include zero, because other sales gain weight (Lahore 2022 most of all).
- Recent errors against the distribution in rupees (`code/safety_proceeds.py`): with the safety-first rule's own fallback Rs32 more per 40 kg with equal weights for the harvests (90 percent interval Rs3 to Rs60); in the other three versions of the comparison the interval reaches zero. New last column in Table 5.
- Eleven against seven models (`code/model_sets.py`): with the seven price-only models of the U.S. test the difference between recent errors and distribution changes in 20 of the 60 market-seasons, by -23.0 points in the harvest of 2025, +7.7 in 2022, +7.5 in 2023 and +6.8 in 2024; over the 13 harvests by -0.63 points (-4.40 to +2.65).
- The corrected wholesale row and the two neural networks (`code/unit_check_networks.py`): trained again for April 2025 from five random starts, with and without the row. Leaving it out moves one to three of the 60 sales of the median and one to three of those of the recent errors, all in the harvest of 2025, and none of the distribution's; another start with the same data moves up to two. In all ten runs both main comparisons keep their sign and an interval that includes zero (distribution minus median -2.24 to -0.36, recent errors minus distribution +1.70 to +3.13). DeepAR's lowest quantiles can fall below zero; refitted quantiles below 1 percent of the current price are now set to it, also for the co-authors' runs (`code/deep_refits.py`).
- Text: "no statistically detectable average gain" in the abstract and the introduction; one new paragraph in Section 7.5 (a small margin, a large consequence); the two ways of averaging the score difference named; Section 7.9 says that the registered file of 2026 marks settled and open sales, and what the set of models changes; Section 9.2 claims no channel for the link to the world price; Section 10.1 names the random start of the two networks as a limit; the conclusion names the threshold and the seven models. New supplement tables S15 and S28; the numbers of later supplement tables moved by one or two.
- Repository: `docs/headline_numbers.csv` names the file and the entry behind every number of the abstract and the conclusion; the unit tests that use made-up inputs (38) and those that read stored results (3) can be run apart; the README states the numerical tolerances. `code/verify_numbers.py`: 1,205 checks, all match. A full run on a fresh copy, in one go and from one commit, took 68 minutes and rebuilt 184 files, all identical to the stored ones (`docs/run_manifest_v1.24.json`); 41 unit tests passed.
- Size: main text about 12,700 words, 9 tables, 6 figures, 42 pages; the abstract has 150 words. The supplement has 56 tables, 6 figures and 85 pages.
- Not done: the U.S. test (waits for its filing on OSF), the files from the co-authors' computers, the hand check by a co-author, three studies to be read in full, the Ministry's answer on the corrected row.

## v1.23 (December 23, 2026)

- Answers an outside review of v1.22. No earlier result changed. All new analyses are exploratory; they were written down before they were run in `docs/analysis_spec_v1.23.md` (parts 3-13), whose last section lists the few additions. The review's main points: show whose advice changed each sale and how much two sales of 2025, single harvests and the window of past errors matter; put protection and proceeds of the safety-first rule side by side; score the forecasts on the decisions they serve; make the U.S. protocol and its code agree before filing.
- Who changed the sale (`code/decision_accounting.py`): in 41 of the 60 market-seasons the median, the recalibrated distribution and the recent errors sold in the same month; only the recent errors differed in 11, only the distribution in 5, both together in 1, and all three in 2. Lahore and Multan in 2025 (+52.8 and +61.0 points) make up 78 percent of the difference between recent errors and distribution (+2.24). Without any one or two harvests the distribution minus the median lies between -1.58 and +0.95, the recent errors minus the distribution between -0.35 and +3.92, and the recent errors minus the median between +0.10 and +2.58.
- Why the windows of 24 and 36 months part in 2025 (same script): in Lahore in May the errors of the last 24 months make waiting worth 2.1 percent less than selling; with the 12 months before them, which hold large misses in the other direction, it is worth 0.7 percent more.
- Protection and proceeds (`code/safety_proceeds.py`): with the shared fallback and without 2025, sales below cost fall from 4 to 3 of 55 (Lahore 2024). Both descriptions of risk fall short in the same sales by the same amounts; the recent errors brought in Rs34 more per 40 kg than the distribution (Rs24 with the shared fallback), and without 2025 the distribution brought in Rs20 less than the median.
- Scores on the same forecasts (`code/matched_scores.py`): on the 2,160 forecasts that enter the decisions the recalibrated distribution scores 23.1 percent better than the median treated as certain and the recent errors 24.3 percent, against 22.5 and 22.3 percent over all 8,586 forecasts. The better score is thus not confined to forecasts that no sale can use.
- Equation 7 where the advice differs (`code/switch_errors.py`): largest error 0.20 percent of the price for the recalibrated ensemble, no changed sale; for the 24 forecasters 8 of 1,440 sale months change. The screen (`code/screen_payoff.py`) would have changed 25 of 1,152 sales at a cost of 0.06 points on average, but it saves no work, because it needs the recent errors itself. One decision is traced from its inputs to the sale (`code/decision_trace.py`).
- Payment forecasts (`code/guarantee_parts.py`): nine and six months ahead they fail on the chance of a shortfall, not on its size; one month ahead the chance is good and the size too small.
- World price (`code/gap_by_harvest.py`): with domestic wheat more than 10 percent dearer than usual (2015-2017) all 8 sales that M5 changed came earlier than SARIMA's, with domestic wheat more than 10 percent cheaper (2020, 2022, 2023, 2025) 8 of 9 came later. New supplement figure.
- The wholesale row of 2024-25 that we divide by 2.5 (`code/unit_check.py`): as printed it is 2.45 times the WFP price of the same cities and months, after the division 0.98 times (1.00 before July 2024). With LightGBM and the forest refitted without the row, no sale of the ensemble's median, distribution or recent errors changes.
- U.S. test: protocol version 2 (commit f281fd4), before filing and before any U.S. price was downloaded. The seven possible conclusions are now exclusive and the code prints exactly these sentences; both intervals must agree; the technical settings and a log of steps are written down. The numbers of the program are unchanged. With the seven models of the U.S. test the difference between recent errors and distribution in Pakistan is +1.61 points (-0.35 to +3.82).
- For the co-authors: DeepAR and the transformer trained again from five random starts in three versions (`gpu/retrain_deep_models.py`, evaluated by `code/deep_refits.py`), and the whole analysis run on a Mac (`rerun/rerun_on_mac.sh`, `code/compare_run.py`). Both are sent out; no result is in this draft.
- Data notes: `data/README.md` lists SHA-256 checksums of all eleven source files, also of the eight that are not redistributed. The six panels were rebuilt from these files on December 23 and are identical to the stored ones.
- Text: new introduction, which starts from the cost of a distribution; Section 7.5 rewritten around whose advice changed the sale, with a new Table 5; Sections 7.6-7.9, 8 and 9 shortened; new conclusion (what was simulated, where the results are sensitive, what an adviser still needs to know). Figure 4 has three panels and names the two pivotal sales. New reference: Landman et al. (2026).
- `docs/hand_check_v1.23.xlsx` has two more sheets (the two sales of 2025; the shortfall avoided in every version of the safety-first rule). `code/verify_numbers.py`: 966 checks, all match; 37 unit tests (29 of the core, 8 of the U.S. test). A full run on a fresh copy rebuilt 178 files, all identical to the stored ones (`docs/run_manifest_v1.23.json`).
- Body text of Sections 1-10, without the declarations: about 12,300 words (v1.22: 12,638 by the same count); 9 tables, 6 figures and 40 pages. The abstract has 150 words. The supplement has 54 tables, 6 figures and 81 pages.
- Not done: the U.S. test (waits for its filing on OSF), the refits of the two networks and the run on a Mac (with the co-authors), dated bids or receipts, the Ministry's answer on the corrected row.
- Repository (December 24): author names and messages in the commit history changed, and with them the commit numbers. No file changed. `docs/commit_map.csv` lists the old and the new numbers; the two in this file are new ones.

## v1.22 (December 23, 2026)

- Answers an outside review of v1.21. No earlier result changed. All new analyses are exploratory; they were written down before they were run in `docs/analysis_spec_v1.22.md` (parts 1-6, 8 and 9), and the few additions made after the first results had been seen are marked there (part 7 and the end of part 9). The review's main points: the two ways of describing risk had only been compared through the median, the safety-first result mixed two steps of the rule, and Equation 7 and one comparison in Section 7.4 were not exact.
- The two descriptions of risk compared directly (`code/risk_pair.py`): the median plus recent errors against the recalibrated distribution. Same sale month in 42 of 60 market-seasons, recent errors later in 16 and earlier in 2; +2.24 points of mean realized value (90 percent interval -1.38 to +6.00), +1.58 of seasonal CE, +0.52 without 2025. With error windows of 24, 48 and 60 months and all errors the difference is -0.60, +0.64, -0.27 and -0.71. v1.21 said that recent errors "matched" the distribution; v1.22 says that the data show neither which is better nor that the two are equivalent.
- The descriptions of risk compared by proper scores (`code/risk_scores.py`): over all 8,586 forecasts the quantile score is 0.124 for the median treated as certain, 0.096 for the recalibrated distribution and 0.097 for the recent errors (difference +0.0002, -0.0023 to +0.0028), although the distribution changed the sale month in only 8 of 60 market-seasons; at the cost of production the Brier score and the CRPS of the forecast shortfall are close as well.
- The safety-first rule taken apart (`code/safety_first_audit.py`): with the rule's own fallback for months without a safe sale, sales below the cost of production fall from 9 of 60 to 2, as reported in v1.21; with one fallback shared by all ways of giving advice they fall only to 7. Five of the seven avoided sales thus come from ranking unsafe options, not from finding safe months. The abstract, introduction, discussion and conclusion now say so.
- Data audit (`code/data_audit.py`): repeats by market and season, every filled and corrected value, the date from which each input is treated as known, and the ensemble without the Lahore-Multan average in the training data of LightGBM and the quantile forest (H1 -0.59 instead of -0.36 points).
- Forecast audit (`code/forecast_audit.py`): misses of the 80 percent interval by side and lead, forecast tails cut off at the outermost quantiles, the foundation models on one common window. The number of forecasts that allow a net payoff of zero or less is counted exactly: 121 of 239,904 in the scored seasons, all from the recalibrated DeepAR and transformer. The 175 of 247,792 given up to v1.21 came from a simple screen and was an upper bound.
- Theory (`code/theory_checks.py`, `code/worked_decisions.py`): Equation 7 now holds for the log of the net payoff (up to v1.21 it was written for the log price, which ignores the storage fee), and its errors are reported. The comparison in Section 7.4 of the gap that the forecasts expected with the effect that the test of H1 could detect is withdrawn, because the two measure different things. New: what followed each of the eight switches, near ties, one date chosen in May (rule A) for all six ways, and two decisions written out in rupees.
- Processor (`code/kernel_check.py`): SARIMA, ETS, MS-AR and M5 refitted with OpenBLAS's Haswell kernels. One of the ensemble's 60 sale months changes (Multan 2022), H1 is -0.48 instead of -0.36, and no sale month of the safety-first rule changes. `code/convergence_check.py` reports the convergence status of every maximum-likelihood fit under both settings; taking the solution with the higher likelihood for every fit changes the same single sale month.
- World price (`code/world_price_checks.py`): 2022 and 2025 make up 94 percent of M5's gain over SARIMA (+0.42 points without them); the real series ranks first among all shifted series and among whole-year shifts (rank p-values 0.005 and 0.06); with the pull re-estimated on resampled blocks the gain lies between +3.43 and +5.87 points in 90 percent of 500 draws.
- Price guarantee (`code/guarantee_diagnostics.py`): bias, absolute error, error in percent of the support price and concentration of the payment errors; a payment forecast from recent errors; the comparison of the final and the known floor on the same 24 city-harvests, which shows that the change of rank reported in v1.21 comes from the harvests compared. "Realized payment" is now "hypothetical shortfall", because nobody received the 2024 amount.
- A second program (`code/second_chain.py`) that shares no code with the others goes from the stored forecasts of the eleven models to all 1,080 sales behind Table 4 and to the scores of the descriptions of risk, and finds the same values. `docs/hand_check_v1.22.xlsx` (made by `code/make_hand_check.py`) leads a co-author through seven calculations by hand from the raw prices.
- An outside test on U.S. farm prices of winter wheat, corn and soybeans is written and locked in `external_us/` (commit c1ad618): protocol, code and tests on made-up data. It runs once, after its protocol has been filed on OSF; no U.S. price has been downloaded.
- Text: Section 5.2 defines the six descriptions of risk before the models are listed; the hypotheses, estimates and assumptions of the sign-flip test are stated in Sections 6.3 and 6.4; Sections 6.5, 7.4 and 7.5 are rewritten; five of the six main figures are new or redrawn (`code/make_figures_v122.py`, now `make_figures_v123.py`; the values behind each are in `results/figure_data/`). New references: Blakeslee (1997), Albuquerque et al. (2024, in place of a 2021 working paper), Stratigakos et al. (2025), Hemerik and Goeman (2018).
- `code/verify_numbers.py`: 611 checks in all, all match; 29 unit tests. `code/run_manifest.py` writes `docs/run_manifest_v1.22.json`: versions, processor, kernels, seeds and SHA-256 checksums of every input and output of the full run.
- Portability: two of the new scripts (`forecast_audit.py`, `theory_checks.py`) compared H1 with the fixed value of the paper's own processor setting, which would have stopped `run_all.sh` on other computers. They now compare it with the value of the same run. No result changes. Found on December 23 by a trial run with other matrix routines and with worker processes started as on a Mac.
- Removed as superseded: `code/make_figure1.py` and two old figures. The names of outside experts are left out of code comments until they have given permission to be named.
- Body text of Sections 1-10, without the declarations: about 12,600 words; 8 tables, 6 figures and 40 pages. The abstract has 150 words. The supplement has 45 tables and 72 pages.
- Not done: refitting DeepAR and the transformer without the Lahore-Multan average (needs a GPU); dated bids or receipts; the result of the U.S. test.

## v1.21 (December 21, 2026)

- Answers an outside review of v1.20. Every earlier number is unchanged. The two new analyses are exploratory, and they and a correction of the text of Section 6.7 are listed in Table S5.
- Correction, no number changed: up to v1.20, Section 6.7 stated the condition under which point and probabilistic advice differ for one direction only (point advice waits and probabilistic advice sells) and called the average wedge an upper bound on what the distribution is worth. v1.21 gives the exact condition for both directions, with the tie rule (both kinds of advice sell on a tie), and calls the bound local, because it holds the later sale month fixed. At γ = 2, in 122 of the 290 decision months in which the advice of the 24 forecasters differed, point advice sold and probabilistic advice waited; for the recalibrated ensemble all 8 differences went the other way. `code/decision_boundary.py` now records these directions (`direction_gamma2` in `results/decision_boundary.json`), and `tests/test_core.py` adds four tests: the review's counterexample (a right-skewed forecast that waits while the median sells), its mirror image, the tie rule, and the exact condition in 400 random cases.
- `code/risk_information.py` (new, exploratory): six ways of turning the recalibrated ensemble's forecasts into advice on the same 60 market-seasons (median treated as certain, mean treated as certain, the median plus the spread of the ensemble's past errors from all earlier origins or from the previous 36 months, the distribution as issued and after recalibration), each through rule B and the safety-first rule. Under rule B the recent-error spread gained +1.67 points of CE over the median (one-sided p = 0.092) and the full error history lost 0.93, against +0.09 for the recalibrated distribution; for the safety-first farmer, the recalibrated distribution and the recent-error spread both cut sales below the cost of production from 9 of 60 to the same 2, five of the seven avoided in 2025. Values computed afresh are rounded to the 8 decimals of the row files, so that identical decisions give exactly zero differences.
- `code/guarantee_payment_errors.py` (new, exploratory): how well the forecasts of Section 8 predicted what a guarantee at the support price would have paid, in rupees per 40 kg (Lahore and Multan, 13 harvests). At the floor finally set, nine and six months ahead the distribution's expected payment (root mean squared error Rs327 and Rs250) was less accurate than the single-number value (Rs310 and Rs241), and both were less accurate than no payment (Rs166) or the share paid in earlier harvests (Rs152); one month ahead the two were close (Rs124 and Rs126). At the floor known when each forecast was made, the distribution did slightly better than the median nine months ahead (Rs168 against Rs178). Brier scores are compared with the frequency of payments in earlier harvests, which was known at the forecast date.
- Text: the title drops "Across Policy Regimes"; the abstract has 150 words (the journal's limit is 100–150) and leads with the plan's reading of H1 (−0.36 points, 90 percent interval −2.5 to +1.8) and the 52 of 60 market-seasons in which the two kinds of advice chose the same month; the introduction states the answer more narrowly and lists five findings, the first and fourth from planned tests; Section 6.6 names the three H1 estimates (the plan's reading, the risk-adjusted reading and the pooled description); new Section 7.5 on how much risk information the decision needs (Table 4), with later subsections renumbered (old 7.5–7.8 are now 7.6–7.9); Section 7.9 reports the 2026 decisions at the registration cutoff by H1 and H6; Section 8 is a short conditional valuation that separates the chance of a payment, the expected payment and procurement, with the payment-error table (Table 8); Sections 9 and 10 are rescaled to the evidence.
- Moved to the online supplement: the table of decision rules (old Table 2, now Table S4, Section S6) and the support price at each harvest (old Table 8, now Table S16, Section S19). New in the supplement: Section S11 (risk information by season, Table S6) and the payment forecasts by model and panel (Table S17, Section S20), which also restores the 2027 values from SARIMA+R and ECM+R. The constant in the Brier comparisons of Section 8.1 is now the frequency in earlier harvests; the in-sample constant of v1.20 is kept in Table S17.
- No longer cited in the main text: Daily Times (2025), Profit (2025b) and Longstaff and Schwartz (2001); the last is cited in the supplement (Table S4).
- Not adopted before submission: new data, new OSF filings or new claims about M5; predicting switches out of sample; lower-tail weighted scores; a second crop or country; farm-gate receipts; the 2026–2027 outcomes; the anonymized submission package.
- Body text of Sections 1-10, without the declarations: about 12,000 words (v1.20: 12,200); 8 tables and 6 figures; 39 pages. The supplement has 31 tables and 57 pages; supplement sections from S6 and tables from S4 on are renumbered.
- `code/verify_numbers.py`: 168 new independent checks of the new results, the directions and the 2026 status counts (390 in all, all match).
- `README.md`: the badge reads "Analysis plan (OSF)", and the note on exact reproduction is replaced by a dated run log: on December 21, 2026 a fresh copy run with `OPENBLAS_CORETYPE=SkylakeX bash run_all.sh` rebuilt all 160 tracked result and figure files, and all match the stored ones (verify_numbers 390/390, 16 unit tests).
- Reproducibility: exact reproduction depends on OpenBLAS's kernels. With the Haswell (AVX2) kernels, which the machine used for this release presets, the statsmodels forecasts (SARIMA, ETS, MS-AR and so M5) differ in about the fourth significant digit, a few decisions close to break-even change, and 104 of the 160 files with them (for example H1's certainty-equivalent reading −0.02 instead of +0.09). `run_all.sh` now selects the SkylakeX (AVX-512) kernels, with which the stored results reproduce exactly, on a CPU with AVX-512 unless `OPENBLAS_CORETYPE` is already set; the paper's data availability statement says so. Two correlations in `results/decision_boundary.json` that an earlier run with the Haswell kernels had changed by 3 × 10^-16 are back to the values of the SkylakeX run.

## v1.20 (December 20, 2026)

- Answers an outside review of v1.19. Every earlier result is unchanged; the one new analysis is exploratory and listed in Table S4.
- `code/m5_fx_decomposition.py`: M5's gap to the world price is the domestic price in dollars minus the US HRW price in dollars, so its deviation from the average splits into a part that carries the exchange rate and a dollar-wheat-price part. M5 rebuilt with a pull on each part alone and on both with separate slopes, each slope re-estimated every April; with the two slopes forced equal the code gives M5's forecasts exactly. Primary panel, rule B, gamma 2, probabilistic advice, minus SARIMA: the domestic part alone +1.07 points (p = 0.26), the world part alone -0.79, both with separate slopes +4.39 (p = 0.017), M5 +5.75. The seasons do not fit exchange-rate pass-through: over the year before May 2022 the world price in dollars rose 76% and the exchange rate (rupees per dollar) 20%, while the domestic price in dollars stood 14% above its average; in 2025 the exchange rate moved +0.9%; in 2023, its largest rise (+54%), M5 lost 2.04 points. The 202 placebo world prices of Section 7.7 already kept the actual exchange rate, and none matched M5. On flour prices the domestic part alone did as well as M5 (+4.31 against +4.21). New paragraph in Section 7.7; new Tables S10 and S11 in Section S15.
- Text: the abstract (no p-values; 2024-2026 framed as a stress test; M5's lead described as not significant in the planned test) and the introduction; the stress-test framing also in Section 9.1; why rule B is the main rule and rule D a check (Section 6.4); the exact form of the floor mixture back in Section 5.3; the shape part of the swap test described as narrow by construction (Section 7.5); the range of M5's gain under farm-gate margins in Section 7.6; Section 8 framed as an illustration of the method rather than a costing, with the point that a model fitted under one policy need not describe prices under another (Section 8.1) and a rewritten fourth implication (Section 9.5); the safety-first farmer linked to the answer in Section 9.1; one sentence on a recalibration factor for each horizon in Section 9.3. The third limit of Section 8.1 is now part of the sentence on policy change.
- New reference: Lucas (1976).
- Not adopted: waiting for the 2026 season. The authors decided to submit before February 2027 with the current data. WFP prices appear with a lag of about three months (on December 4, 2026, Lahore and Multan ran to August 2026), so January 2027 prices for all five markets are not expected before spring 2027; the registered tests are scored when they appear.
- Left for the submission package: the draft box, the declarations in brackets, anonymous repository and OSF links, and Word equation objects.
- Body text of Sections 1-10, without the declarations: about 12,200 words (v1.19: 11,600); still 8 tables and 6 figures; 39 pages. The abstract has 250 words. The supplement has 27 tables (two new) and 53 pages; supplement tables from S10 on are renumbered (old S10-S25 are now S12-S27).
- `code/verify_numbers.py`: 63 new independent checks of the new results, the farm-gate range and the per-horizon recalibration scores (222 in all, all match).

## v1.19 (December 20, 2026)

- Shortens the main text for submission. No analysis, test or number changed: every number still comes from `results/paper_numbers.json`, which is unchanged, and every decimal number in the v1.19 text also appears in v1.18.
- Body text of Sections 1-10, without the declarations: about 11,600 words instead of 15,100; still 8 tables and 6 figures; 38 pages instead of 44. The abstract has 248 words.
- Condensed: the introduction (policy timeline, findings, contributions and outline), the forecasting setup, models and recalibration, the decision framework, every results section, Section 8, the discussion, the limitations and the conclusion.
- Moved to the online supplement, with a short pointer in the main text:
  - new Section S10, M5 and the error-correction regression (from Section 7.5);
  - new Section S17, the value of the support price in detail (from Section 8.1: the break years, the forecasts made months ahead, who can sell to the government);
  - into existing sections: the training series and N-HiTS notes (S3), the gap as a proxy, the linear pull and the floor mixture (S4), the earlier analysis of the Lahore-Multan average (S6), rule D and the data checks (S13), the full account of the trade-aware model (S15), and the full account of the median with a spread from its own past errors (S23).
- Dropped from the main text, as detail: the 2026 price rise by market (now a range across the five markets), the shares of earlier and later sales in 2013-2023, and the normal-theory detectable difference for H6.
- No longer cited: Karandaaz (2017) and State Bank of Pakistan (2022), on warehouse receipts. Mahmood (2022) and Dawn (2023) are now cited in the supplement only.
- Supplement sections from S10 on are renumbered (old S10-S22 are now S11-S16 and S18-S24); table numbers are unchanged.

## v1.18 (December 20, 2026)

- Answers an outside review of v1.17. Every earlier result is unchanged; the new analyses are exploratory and listed in Table S4.
- Wording: three sentences that said no study existed now say what the cited studies do and what this paper adds; "did not pay" and "added little" became "no detectable (average) gain"; gains are what the decisions would have realized at the prices that occurred; Section 6.6 says that the 479,808 simulated decisions all come from 13 seasons; Section 5.3 calls the backtest pseudo-real-time (past vintages of the series are not available).
- `code/season_table.py`: all 13 season-level differences behind H1 and H6, with median and leave-one-out and leave-two-out ranges (Table S23; H1 is zero in 8 seasons, H6's median is +1.41 against a mean of +5.75). The validation panel without the 2024 season, the only decision season that uses the corrected official row: H1 -0.50 (plan's reading) and -0.51 (CE), H6 +4.78 (p = 0.004) (Table 7).
- `code/point_risk.py`: each model's median with a spread from its own matured past errors (all errors since 2010, or the last 36 months). Rule B, gamma 2: the spread helped 3 of 12 models with all errors and 11 of 12 with 36 months (ensemble +1.67, p = 0.092); the models' own recalibrated distributions beat it for 6 and 3 of 12. Rule SF: the ensemble sold below the cost in 15.0% of market-seasons with its median, 6.7% and 3.3% with the past-error spreads, and 3.3% with its own recalibrated distribution (Section 7.4, Table S24).
- `code/fixed_storage.py`: a storage cost of 0.3% of the season's cost of production per month, which does not move with the wheat price: H1 +0.23 (plan) and +0.59 (CE), H6 +5.76 (p = 0.078) (Table 7).
- `code/decile_scores.py`: the foundation-model comparison scored on the nine deciles 0.1-0.9 that every model issues, instead of filling the 0.05 and 0.95 quantiles of Chronos-Bolt and TimesFM 2.5; after release every foundation model still did worse than SARIMA (Table S17, Section 7.1).
- `code/mutation_test.py`: look-ahead audit with random data after each origin (8 local models in 8 cases including the policy-change origins of 2024-2026; training rows and inputs of the global models; recalibration; the M5 floor at 432 origin-target pairs against an independent coding of dated announcements; 5,760 decisions). `tests/test_core.py`: 12 unit tests of the decision and scoring core. Both run in `run_all.sh` (Section 5.3, Section S19).
- `verify_numbers.py`: 37 new checks (159/159).
- References: 40 were checked at Crossref (DOIs resolved and compared with title, first author and year; none retracted). Two DOIs pointed to other papers and are corrected: Burke, Bergquist and Miguel (2019), now 10.1093/qje/qjy034, and Deaton and Laroque (1992), now 10.2307/2297923. DOIs were added for Granger and Pesaran (2000) and Antonovitz and Roe (1986). The other references are still to be checked.
- `code/hand_check_rows.py`: rows for a co-author to recompute by hand (the value of one sale, one season-level difference, one quantile score, one sign-flip p-value).

## v1.17 (December 19, 2026)

- Answers a second email from the agricultural economist who suggested the safety-first check: how far above breakeven the reference point should be, and whether breakeven fits farmers who eat part of their grain. Every result of v1.16 is unchanged; `code/safety_first.py` reproduces each earlier setting exactly.
- The margin: in 2013-2024 the support price stood a median of 12 percent above the Agriculture Policy Institute's cost estimate for the same crop (1 percent in 2019 to 76 percent in 2023), so the check with a 10 percent margin is close to the margin that the support price usually gave (Section S13).
- Home use: estimates of the share of wheat that farm families keep range from almost one third (Competition Commission of Pakistan, 2020) through 44 percent in the Punjab (Davies et al., 2026) to 59 percent (Davies & Ejaz, 2025). New reference points for an owner who pays the cost of the whole crop, without land rent, out of the grain he sells: that cost divided by the share sold (settings `ms67`, `ms56` and `ms41`). Probabilistic advice from the recalibrated ensemble sold below them in 10.0, 35.0 and 75.0 percent of market-seasons, against 20.0, 43.3 and 81.7 percent for point advice; the distribution gave fewer such sales for 24, 24 and 23 of the 24 forecasters, and more for none. The unconfirmed 2013 cost without land rent is checked at 10 percent lower and higher, with the same counts.
- Cites Eronmwon (2025), a dissertation in which information on expected production cost and prices raised pre-harvest hedging, in Section S13.
- One sentence added to the safety-first paragraph of the main text (Section 7.6), a paragraph to Section S13, three rows to Table S7, and the Table S4 row updated. New references: Davies and Ejaz (2025), Davies et al. (2026), Eronmwon (2025).
- `verify_numbers.py`: 12 new checks, recomputed from the row file and the data files: the home-use reference points, the shares of sales below them, the counts of forecasters, and the support price's margin (122/122).

## v1.16 (December 19, 2026)

- Answers a review of v1.15 by the authors' advisor. No result changed; every new number in the text comes from the existing result files.
- Fixes: the list of exploratory sections at the start of Section 7 (a range ran from the main text into the supplement); the abstract gives the two readings of H1 as two numbers, not as a range; Section 7.4 says that the realized difference is averaged over market-seasons; Section 8.1 says that no support price was set in 2025; the reference to the analysis plan no longer asks to confirm the contributor list (on OSF only the first author is listed).
- Section 6.7: for a lognormal forecast the median is what a farmer with log utility would act on, so it is a demanding benchmark; Section 7.4 now gives the results against point advice at the mean.
- Section 5.2 summarizes the 12 approaches and the information each uses; Section 7.1 gives the foundation models' scores; the introduction's point on the price guarantee is lighter.
- Referee questions answered in the text: why M5 did better than the error-correction regression (7.5), what the other recalibration rules are (9.3), why the 2026-2027 support-price values rest on recalibration (8.1), and why the test of M5's distribution is weak (7.2).
- Figure 4: every one of the 290 months in which the advice differed lies in the band, including those outside the axes (`make_figures_v3.py` writes the count to `results/fig9_axes.json`; checked in `verify_numbers.py`, 110/110).
- Cites the second OSF addendum (Hashaam, 2026c; https://osf.io/qfkcj).

## v1.15 (December 18, 2026)

- Adds a short theory of when the full forecast distribution can change a sell-or-hold decision (Section 6.7, Equations 6 and 7) and tests its three predictions (Section 7.4, new Figure 4): `code/decision_boundary.py`.
- Adds a swap test of the center and the shape of the forecasts: M5's median with SARIMA's spread and the reverse (Section 7.5): `code/swap_test.py`.
- Adds a trade-aware version of the regime-aware model M5, whose world-price pull acts only while the import or export channel that would close the gap is open (Section 7.8 and a row in Table 10). It is built on a dated timeline of 51 trade decisions, 2007-2026, checked against their sources by the co-authors: `data/compiled/trade_policy_timeline.csv`, `code/trade_state.py`, `code/m5_trade.py`. It did worse than M5.
- New abstract and introduction sentences on these results; the target journal is the International Journal of Forecasting. The history of the drafts moves from the draft note to this file.
- Numbering: the subsection on the timing of the plan is now 6.8; Figures 4-8 of v1.14.2 are now Figures 5-9.
- Adds a check with a farmer who puts safety first (Roy, 1952; Telser, 1955): his first aim is to keep the chance of selling below the cost of production under 10 percent. The cost is the Agriculture Policy Institute's estimate for the Punjab, 2013-2024 harvests, carried forward for 2025 (`data/compiled/wheat_cost_of_production.csv`, `code/safety_first.py`). Probabilistic advice from the recalibrated ensemble sold below the cost in 3.3 percent of market-seasons against 15 percent for point advice, with fewer such sales for all 24 forecasters, but the evidence rests on three seasons, mostly 2025. One paragraph in the robustness section of the main text, and Section S13 with Table S7 in the online supplement; suggested by an agricultural economist outside the team.
- All five analyses are exploratory and listed in Table 6. No earlier number changed.
- First step toward a shorter paper: material moves to an online supplement (a separate Word file, with sections, tables and figures numbered S1, S2, ...), and the introduction, related work, discussion, limitations and conclusion are shortened. From the introduction to the declarations the main text has about 17,300 words (including tables and captions), against about 28,700 in v1.14.2, with 8 tables and 6 figures; further shortening is still to come.

## v1.14.2 (December 7, 2026)

- Two clarity fixes, numbers unchanged: the caption of Table 18 explains why the single-number value of the support price can sit slightly above its expected payment (2017 and 2023); Table 19 and Section 8.2 say "in parentheses", as the table prints.

## v1.14.1 (December 7, 2026)

- Four small inconsistencies found by a reader: the exchange-rate statistics in Section 4.3 and Appendix E; the count of forecasters in Section 7.7; "seven ... six of those seven" harvests in Section 9.1; the coverage dates in Table 3.

## v1.14 (December 6, 2026)

- Three checks suggested in comments on v1.13: decisions taken a month before the sale (Section 7.7); season-bootstrap ranges for the guarantee's loss ratios and value per rupee (Section 8.3); a check of the early exchange rates against the State Bank and World Bank series (Section 4.3).

## v1.13 (December 4, 2026)

- Answers a fourth outside review: the premiums and payouts of the price guarantee are added up in percent of each harvest's expected price (Section 8.3); a shorter abstract; clarifications in Sections 7.6, 7.9, 8.4, 9.4 and 9.5.

## v1.12 (December 4, 2026)

- Answers a third outside review: the abstract and introduction are reframed around the two decisions; other rules for recalibrating the forecasts are tested (Section 9.3); support-price values from forecasts made at sowing and ranges across forecasts are added to Section 8; the support-price values are stated to be actuarial, not option prices.

## v1.11.1 (December 4, 2026)

- Cites the OSF registration of the prospective test of the 2026 season (Section 7.10).

## v1.11 (December 2, 2026)

- Restructures the paper around two decisions, the farmer's sale timing (Section 7) and the state's price guarantee (Section 8), with exploratory analyses of cash needs, credit and farm-gate prices (Section 7.9) and of the design of a price guarantee (Sections 8.2-8.4).

## v1.10 (November 28, 2026)

- An exploratory valuation of the support price as insurance.

## v1.9.1 (November 21, 2026)

- Three follow-up points to the second outside review, including season-level detail for the risk-aversion check.

## v1.9 (November 21, 2026)

- Answers a second outside review.

## v1.8 (November 21, 2026)

- Names the AI models used.

## v1.7 (November 21, 2026)

- Adds the link to the code repository and a statement on the use of AI tools.

## v1.6 (November 21, 2026)

- Answers an independent review.
- Correction: the support-price floor of M5 is mixed into the forecast exactly as Equation 1 states, and the floor for the December 2025 and January 2026 origins is coded with the information public then.

## v1.5 (November 21, 2026)

- Two exploratory checks of the world-price result (Section 7.8).

## v1.4 (November 21, 2026)

- Correction: the Markov-switching model is seeded and failed fits are retried, so every number can be reproduced exactly.

## v1.2 and v1.3 (November 21, 2026)

- The draft notes did not describe these versions.

## v1.1 (November 21, 2026)

- Correction: information that was not yet public is removed from the support-price floor of M5.

## v1.0 (November 21, 2026)

- First full draft.
