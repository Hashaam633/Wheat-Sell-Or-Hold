# The analysis of draft v1.22 on an Apple computer

A co-author ran the whole analysis on December 24, 2026, on an Apple M1 (macOS 26.5.2, Python 3.13.18, the library versions of `requirements.txt`, Apple's Accelerate routines) with `rerun/rerun_on_mac.sh`. The run used commit a0ff63a, which is c57add1 in the present history (`docs/commit_map.csv`): the code and results of draft v1.22 plus the two folders for the co-authors. The analyses of drafts v1.23 to v1.25 were not part of it. The forecasts of the two neural networks and of the foundation models were read from storage; all others were made on that computer. The version that is submitted will be run there again.

| File | What it is |
|---|---|
| `rerun_summary.txt`, `rerun_report.json` | The report of the run, as the co-author sent it |
| `paper_numbers_mac.json.gz` | `results/paper_numbers.json` as computed there |
| `paper_numbers_reference.json.gz` | the stored file of the same commit |
| `differences.csv` | every number that is not identical: both values, absolute and relative difference (made by `code/rerun_differences.py`) |

The report came in a file `wheat_rerun_report.zip` with the SHA-256 checksum `ef48596045e90b546bd8ecbd1fca50b63cfc2f77235540f9f500ba20c09acea1`. It also held the log of the run and two row files, which are not stored here.

`results/rerun_differences.json` has the summary: which models differ, why 22 entries exist on one side only, which 25 of 3,872 p-values lie on the other side of 0.05. Section S11 of the paper's supplement (draft v1.25) describes it.

Lists that are sorted by a score are compared model by model. In two lists (`mcs_all`, `stepm_all`) the Markov-switching model and the ensemble, whose scores are nearly equal, trade places on the Apple computer. That is why the count of identical numbers in `differences.csv` is two higher than in the report, which compares by position.
