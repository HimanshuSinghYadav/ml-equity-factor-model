# Machine Learning Equity Factor Model: Replicating AIPT on US Stocks

An independent replication of **Artificial Intelligence Pricing Theory (AIPT)** from Didisheim, Ke, Kelly and Malamud, *"APT or 'AIPT'? The Surprising Dominance of Large Factor Models"*, using the Gu–Kelly–Xiu (2020) dataset of 94 stock characteristics.

The paper argues that the best asset pricing model is not a small one with a handful of factors but a very large one, with hundreds of thousands of nonlinear factors, estimated with heavy shrinkage. This project rebuilds the model from scratch and tests it out of sample from 1996 to 2021.

## Main results

Out-of-sample, July 1996 – November 2021 (305 months), rolling 360-month estimation window, ridge penalty z = 10⁻³.

**Sharpe ratio by model size and universe**

| Model | All stocks | Top 1,000 | Top 500 |
|---|---|---|---|
| AIPT, P = 3,600 | 1.99 | 1.29 | 1.30 |
| AIPT, P = 36,000 | 2.86 | 1.74 | 1.67 |
| **AIPT, P = 360,000** | **3.35** | **1.86** | **1.72** |
| Linear, 94 characteristics | 2.52 | 1.21 | 0.79 |
| Fama–French 6 factors | 0.82 | 0.82 | 0.82 |
| AIPT after 10 bp trading costs | 2.68 | 1.23 | 1.15 |

Costs are 10 bp per dollar traded plus a 2.51% annual borrow fee on short positions. All other rows are before costs.

**Key findings**

- **Complexity helps.** The Sharpe ratio rises from 0.64 at P = 36 to 3.35 at P = 360,000, as the paper predicts (paper: 3.8 with 132 characteristics).
- **Nonlinearity matters.** The random features add 0.83 to the Sharpe ratio over the linear model, and 0.93 among the largest 500 stocks.
- **Not explained by known factors.** The alpha against FF6 is 29% a year at 10% volatility (t = 15.2).
- **Lower risk than the market.** At 10% volatility and after costs, the maximum drawdown is 17.2%, against 37.1% for the market. The strategy is up in 80% of months.
- **Large stocks.** Results are lower but consistent with the paper's mega-cap figure of about 1.7.

## Files

| File | Contents |
|---|---|
| `AIPT_project.ipynb` | The full analysis with its outputs: data, random Fourier features, rolling ridge SDF, benchmarks, trading costs, large-stock robustness, drawdowns, distillation, look-ahead checks |
| [`AIPT_presentation.pdf`](AIPT_presentation.pdf) | Slides: the paper's theory and findings, and the results of this replication |
| `gkx_characteristics.csv` | The 94 characteristics with descriptions (read by the notebook) |
| `requirements.txt` | Package versions used |

## How to run

**1. Install the requirements** (Python 3.12):

```bash
pip install -r requirements.txt
```

**2. Get the data.** Download the Gu–Kelly–Xiu `datashare` file from [Dacheng Xiu's website](https://dachxiu.chicagobooth.edu), unzip it, and convert `datashare.csv` to Parquet in the main folder of this repository:

```python
import pandas as pd

path = "datashare.csv"
types = {c: "float32" for c in pd.read_csv(path, nrows=0).columns}
types.update(permno="int32", DATE="int32")
pd.read_csv(path, dtype=types).to_parquet("datashare.parquet", index=False)
```

The data are not included here because of their size (3.8 GB as CSV, about 790 MB as Parquet) and because they belong to their authors.

**3. Run `AIPT_project.ipynb` from the main folder.** It takes about 35 minutes on a 10-core Mac with 16 GB of RAM (about 24 for all stocks, the rest for the large-stock runs). The notebook downloads the Fama–French factors itself, saves factor returns and stock weights to `cache/` (about 3 GB), and writes the result tables to `results/`.

## Differences from the paper

| | Paper | This replication |
|---|---|---|
| Data | JKP, 132 characteristics, 1963–2023 | GKX, 94 characteristics, July 1966 – November 2021 |
| Returns | CRSP, including delisting returns | Backed out from `mom1m`; missing returns set to zero |
| Universe | NYSE/AMEX/NASDAQ, nano caps removed | Bottom 10% by size removed (no exchange codes in GKX) |
| Out-of-sample period | February 1993 – November 2023 | July 1996 – November 2021 |
| Random features | Small models averaged over 20 draws | One draw (seed 0) |

## Reference

Didisheim, A., Ke, S., Kelly, B. and Malamud, S. *APT or "AIPT"? The Surprising Dominance of Large Factor Models.*

Gu, S., Kelly, B. and Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273.
