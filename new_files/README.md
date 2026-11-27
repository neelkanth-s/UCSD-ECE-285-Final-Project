# UCSD ECE 285 Final Project: i.n.i.d. noise for differentially private PCA

Re-implementation of the i.i.d. and i.n.i.d. Gaussian and Laplace mechanisms of
Muthukrishnan & Kalyani, [arXiv:2302.03511](https://arxiv.org/abs/2302.03511) ([2]), validated on the paper's own
experiments and applied to DP-PCA on two real datasets.

## Setup
    pip install numpy scipy pandas matplotlib

Datasets (not committed; put the CSVs in `data/`):
- `data/housing.csv`: [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices)
- `data/OnlineNewsPopularity.csv`: [UCI Online News Popularity](https://www.kaggle.com/datasets/thehapyone/uci-online-news-popularity-data-set/data)

## Files
| File | Purpose |
| --- | --- |
| `synthetic_functions.py` | Shared setup for the paper's synthetic DP-PCA (data, sensitivity profile, clipping, SRE) |
| `noise_functions.py` | Laplace mechanisms: i.i.d. (Lemma 2) and i.n.i.d. (Theorem 5) |
| `gaussian_functions.py` | Gaussian mechanisms: i.i.d. (Lemma 1) and i.n.i.d. (Theorem 4) for the synthetic setup |
| `experiments_progress_report.ipynb` | Laplace results on the paper's synthetic data (Table III comparison) |
| `paper_sec5_replication.py` | Reproduces Section V of [2] (Figs. 1, 3, 4) and a Monte Carlo check of the noise scales |
| `real_data.py` | DP-PCA pipeline for real data: preprocessing, clipping, Gaussian mechanisms, SRE, sweeps |
| `datasets.py` | Loaders for the two datasets (continuous columns only) |
| `run_gaussian_datasets.py` | Gaussian experiments on both datasets; writes `results/` |

## Real-data pipeline (`real_data.py`)
1. Keep continuous columns only. Center and scale each column (means and scales treated as public).
2. Clip each record's coordinates to per-feature bounds b_i (the 99.5% quantile of |z_i|).
3. Query = upper triangle of the covariance matrix; the sensitivity of entry (i, j) is lambda_ij = b_i * b_j,
   and Delta_2 = ||lambda||_2 exactly.
4. Gaussian noise: i.i.d. sigma = ||lambda||_2 / mu_0; i.n.i.d. sigma_i^2 = lambda_i ||lambda||_1 / mu_0^2.
   delta = 1/N^2.
5. Metric: subspace recovery error (SRE) of the private top-r subspace against the non-private top-r subspace of
   the same clipped data. r is chosen from the largest eigengap.

The Laplace experiments should call `real_data.prepare()` and `real_data.lam_profile()` so both mechanisms share the
same preprocessing.

## Run
    python3 paper_sec5_replication.py     # Section V check (seconds)
    python3 run_gaussian_datasets.py      # real-data Gaussian experiments (a few minutes)
