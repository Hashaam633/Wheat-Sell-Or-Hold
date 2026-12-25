# Log of the U.S. test

Times are Pakistan time (UTC+5). Every line is written when the event happens and is not changed afterwards.

## Events

| Event | Date and time | By | Evidence |
| --- | --- | --- | --- |
| Version 1 of the protocol finished (commit b32ae6a), not registered | December 23, 2026 | authors | git history |
| Version 2 finished | December 23, 2026 | authors | git history |
| Author names and messages in the history of the repository changed, so its commits have new numbers; no file changed. b32ae6a is now c1ad618. In the protocol, the number of the commit with version 1 was updated; nothing else | December 24, 2026 | authors | docs/commit_map.csv |
| After version 2 was finished, further checks of the Pakistani results were run for draft v1.24 (docs/analysis_spec_v1.24.md): waiting thresholds sale by sale, the difference in rupees, which sales change between eleven and seven models, the two networks without the corrected price row. Nothing in the protocol, its code or its choices changed. Two further sets of models wait until the registration | December 24, 2026 | authors | git history; code/model_sets.py |
| One paragraph added to Section 2 of the protocol (what we know when registering): what the Pakistani data showed after version 2 was finished, above all 15 new trainings of two neural networks that are not part of this test (docs/analysis_spec_v1.24.md, docs/analysis_spec_v1.25.md). No question, rule, model, margin or line of code changed. The files prepared for OSF are now called v2c | December 25, 2026 | authors | git history |
| The authors have made the code repository private; the protocol no longer calls it public. No question, rule, model, margin or line of code changed. The files prepared for OSF are now called v2d and hold everything that the test needs | December 25, 2026 | authors | git history |
| Protocol and code registered on OSF | December 25, 2026: filed before 20:39, approved by email before 20:50, status “Embargoed” | Muhammad Hashaam | link: https://osf.io/wr69y; files OSF_Registration_US_Test_v2c.pdf and OSF_US_Test_Code_v2d.zip |
| The filed PDF is v2c, the filed code is v2d. They differ only in PROTOCOL.md, in the words that say whether the code repository is public; the other 20 files have the checksums that the PDF lists. The PDF is the registered text, so PROTOCOL.md in the repository is again the text of v2c, and all 21 files here have the checksums of the PDF. No U.S. price had been opened | December 25, 2026, 20:55 | authors | checksums in the PDF; git history |
| After the registration the two sets of models that had waited for it were run on the Pakistani data (code/model_sets.py; results/model_sets.json). No U.S. data are used in them, and nothing in the protocol or its code changed | December 25, 2026, 20:57 | authors | git history |
| First U.S. price files downloaded | December 25, 2026, after 21:03, when the site still refused the authors' usual connection (403), and before 21:43. Three exports of Quick Stats, one for each crop. The exact time and the connection used follow in a separate line | Muhammad Hashaam | SHA-256 of the files, first 16 digits: wheat 681ef54d457329c8, corn fa6a6d387dbb8d02, soybeans df48b9153b0a3c31; full checksums in results/input_checksums.txt |
| First U.S. price files opened, only to see that they are complete (items, states, years, months, missing values; no prices looked at). The wheat export also has the year 1976, which the code does not use. FEDFUNDS downloaded from FRED at 21:44 | December 25, 2026, 21:43 to 21:45 | authors | SHA-256 of fedfunds.csv, first 16 digits: 7e5e2231b51b8112 |
| The first of the three price files was saved at 21:30, through a VPN connection, because the site refuses the authors' usual connection. The files are the exports of the site itself; anybody can download them again and compare the numbers | December 25, 2026, 21:30 (told at 22:50) | Muhammad Hashaam | checksums above |
| A second program for the test was written, which shares no code with the registered one (check_us.py), before any result was known | December 25, 2026, 21:48 | authors | commit e18800b |
| The test was run once, from start to end, with bash external_us/run_us.sh. No program error, no failed fit, no departure from the protocol | December 25, 2026, 21:45, to December 26, 2026, 00:22 | authors | results/run_times.txt, results/output_checksums.txt, results/us_test_output.txt |
| The second program was run: all 19,412 sales that it compares have the same month and value, and the reading is the same | December 26, 2026, 00:24 | authors | results/check_us.json |
| After the result was known: descriptive numbers that explain it (us_extra.py), and the second program extended to the scores, the fixed selling month, the version with one number for each waiting time and the screen; all of them agree. The paper marks what was added | December 26, 2026, about 00:30 to 00:55 | authors | git history; results/us_extra.json, results/check_us.json |
| The result was added to the registration on OSF as an update, as step 4 of the order of work asks. Text only: a justification and paragraphs at the end of the summary; the two registered files stay as they are | December 26, 2026, reported at 02:31 | Muhammad Hashaam | https://osf.io/wr69y; the text gives the checksums of the downloads, of results/us_results.json and of results/us_rows.csv.gz |
| The page of the registration says that the update was made on December 26, 2026, and that the registration stays private until November 21, 2027 | December 26, 2026, 02:33 | Muhammad Hashaam | screenshot of https://osf.io/wr69y |
| The page of the registration gives the time of the registration as December 25, 2026, 8:38 PM (20:38), 52 minutes before the first price file was saved, and shows the result at the end of the summary | December 26, 2026, 02:34 | Muhammad Hashaam | screenshot of https://osf.io/wr69y |

## Departures from the protocol

None. A departure would be listed here with its date, its reason and the results it can affect, before any result is written up.

| Date | What was changed | Why | Which results it can affect |
| --- | --- | --- | --- |
