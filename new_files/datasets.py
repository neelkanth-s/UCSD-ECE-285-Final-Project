"""Loaders for the two datasets (continuous columns only). Shared by the Gaussian and Laplace experiments.
Put the CSVs in ./data/ : housing.csv (Kaggle, California Housing Prices) and OnlineNewsPopularity.csv (UCI / Kaggle)."""
import glob, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

def _find(pattern):
    for d in (os.path.join(HERE, "data"), HERE, "/mnt/user-data/uploads"):
        hits = glob.glob(os.path.join(d, pattern))
        if hits: return hits[0]
    raise FileNotFoundError(f"{pattern} not found in ./data/ - see README")

def load_housing():
    """California Housing: drop the text column ocean_proximity and the 207 rows with missing total_bedrooms. -> 20433 x 9"""
    return pd.read_csv(_find("*housing.csv")).drop(columns=["ocean_proximity"]).dropna()

def load_news():
    """Online News Popularity: drop url, timedelta (non-predictive), shares (target) and the 14 binary indicator
    columns (data_channel_is_*, weekday_is_*, is_weekend). -> 39644 x 44"""
    df = pd.read_csv(_find("*OnlineNewsPopularity.csv")); df.columns = [c.strip() for c in df.columns]
    binary = [c for c in df.columns if c != "url" and set(df[c].unique()) <= {0, 1, 0.0, 1.0}]
    return df.drop(columns=["url", "timedelta", "shares"] + binary)

DATASETS = {"California Housing": load_housing, "Online News": load_news}
