# Wheat: sell or hold?

**A farmer has just harvested. Sell today, or store the grain and wait for a better price?** This repository tests whether a full price forecast, with its uncertainty, leads to better decisions than a single number.

[Analysis plan](https://osf.io/cgj2a) · [Registered U.S. test](https://osf.io/wr69y) · [Full reproduction guide](docs/REPRODUCIBILITY.md) · [Changelog](CHANGELOG.md)

<img src="docs/readme/result.svg" width="100%" alt="Gain from the full forecast over a single number, in percent of the harvest price. Pakistan: minus 0.36, interval minus 2.48 to plus 1.76. United States: minus 0.01, interval minus 0.35 to plus 0.31. United States, very risk-averse farmer: plus 1.02, interval 0.14 to 2.15.">

Code and data for the paper *When Does Probabilistic Forecasting Pay? Evidence From Grain Sell-or-Hold Decisions in Pakistan and the United States* (draft v1.38, in preparation).

## What we found

All gains are in points: percent of the price at harvest. Brackets are 90% intervals.

| Question | Data | Result |
|---|---|---|
| Does the full forecast earn more than its median? | Pakistan, 13 harvests | No detectable gain: −0.36 (−2.48 to +1.76) |
| The same question | U.S., 42 harvests | Equivalent within one point: −0.01 (−0.35 to +0.31) |
| Can a simple range from recent forecast errors replace the full forecast? This was the main registered test. | U.S., 42 harvests | Yes, within one point: −0.04 (−0.49 to +0.41) |
| Does the full forecast help a very risk-averse farmer? (exploratory) | U.S., 42 harvests | Yes, by utility: +1.02 (+0.14 to +2.15) |
| What does this farmer need for the gain? (exploratory) | U.S., 42 harvests | Only the size of the risk. One sale by it gains +1.13 (+0.28 to +2.26), as much as the full forecast with sales in parts (+1.06). The shape of the forecast adds nothing we could detect |
| And without any forecast of the risk? (exploratory) | U.S., 42 harvests | Selling half at harvest gains +0.72 (−0.18 to +1.90) |
| Is any advice reliably better than selling at harvest? (by utility, exploratory) | U.S., 42 harvests | No |

For U.S. wheat alone, the simple range did slightly worse than the full forecast: −0.55 (−1.10 to −0.04).

## How it works

1. **Collect** monthly wheat prices from five Pakistani markets, plus the world price, exchange rate, inflation and support price.
2. **Forecast** with 12 approaches (seasonal rules, SARIMA, exponential smoothing, LightGBM, quantile forests, DeepAR, a temporal fusion transformer, an ensemble and others) and 4 zero-shot foundation models.
3. **Decide** each month: sell or hold, after storage losses, interest and the farmer's dislike of risk.
4. **Score** each forecast by what the farmer would have received, not only by its accuracy.
5. **Test again** on U.S. wheat, corn and soybeans, with the protocol registered before the run.

<img src="figures/fig1_prices.png" width="100%" alt="Punjab wheat price against the U.S. wheat price in rupees and the support price, 2006 to 2026, with a close-up of the policy changes since 2023">

*Punjab wheat price, the U.S. price in rupees, and the government's support price. The lower panel shows the policy changes since 2023.*

## Check it yourself

A fresh copy takes about eighteen minutes to check:

```bash
pip install -r requirements.txt -r requirements-tests.txt
python code/ingest_colab.py          # join the stored GPU forecasts
python code/score_benchmark.py       # score and recalibrate them
python code/verify_numbers.py        # must end with ALL MATCH
python external_us/check_trail.py    # must end with "everything fits"
python -m pytest -q tests
```

`bash run_all.sh` rebuilds everything in a little over two hours on two CPU cores. It needs a Unix shell; on Windows, use Git Bash or WSL.

**Why you can trust the numbers**

- Separate code recomputes the paper's results: 19,858 of 19,858 checks match ([log](docs/checks_v1.38.txt)).
- A leakage test deletes all data after a forecast date and confirms that the forecasts of the models run locally do not change.
- Every number in the abstract and conclusion is [mapped to the file it comes from](docs/headline_numbers.csv).
- Earlier mistakes are kept and [explained](docs/REPRODUCIBILITY.md#notes-on-reproducibility), not hidden.

## Where things are

| Folder | What is inside |
|---|---|
| [`code/`](code) | Analysis scripts, run in order by `run_all.sh` |
| [`data/`](data) | Raw files, compiled support prices and the panels the models use. [Sources and licenses](data/README.md) |
| [`results/`](results) | Forecasts, scores, decisions and tests |
| [`figures/`](figures) | Figures of the paper and its supplement |
| [`external_us/`](external_us) | The first registered U.S. test, on winter wheat, corn and soybeans: protocol, log, code and results |
| [`external_us2/`](external_us2) | The second registered U.S. test, on sorghum, barley, oats and spring wheat: protocol, log, code and [result](external_us2/RESULT.md) (step 1 does not hold) |
| [`colab/`](colab), [`gpu/`](gpu) | Neural and foundation models, which need a GPU |
| [`tests/`](tests) | Unit tests |
| [`docs/`](docs) | [Full reproduction guide](docs/REPRODUCIBILITY.md), analysis specifications and check logs |

## License and citation

Code is under the [MIT License](LICENSE). Data files keep the licenses of [their sources](data/README.md); please cite those when you use them. A citation for the paper will be added after publication.
