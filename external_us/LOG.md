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
| First U.S. price file opened or downloaded | to be filled in | | file dates; checksums in results/input_checksums.txt |
| The test was run | to be filled in | | results/run_times.txt, results/output_checksums.txt |

## Departures from the protocol

None so far. A departure is listed here with its date, its reason and the results it can affect, before any result is written up.

| Date | What was changed | Why | Which results it can affect |
| --- | --- | --- | --- |
