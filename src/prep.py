"""Shared data loading, cleaning and preprocessing for the AI305 used-cars project.

Every notebook and the deployment app import from here, so the rules are
defined once.  Nothing in this file is fitted on data at import time: the
transformers learn their statistics only when a Pipeline is fitted on the
training split.
"""
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATASET = "turkibintalib/saudi-arabia-used-cars-dataset"
CSV_NAME = "UsedCarsSA_Unclean_EN.csv"

MAX_MILEAGE = 1_000_000   # km; above this the odometer value is not physically plausible
MIN_PRICE = 5_000         # SAR; below this the "price" is a down payment / placeholder

NUM_COLS = ["Year", "Mileage", "Engine_Size"]
CAT_COLS = ["Make", "Type", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Region"]


# --------------------------------------------------------------------------- loading
LOCAL_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", CSV_NAME)


def load_raw():
    """Read the unclean English CSV: download it with kagglehub, or use the copy in data/
    when Kaggle cannot be reached."""
    try:
        import kagglehub
        path = os.path.join(kagglehub.dataset_download(DATASET), CSV_NAME)
    except Exception as e:  # no network / no kagglehub
        print(f"kagglehub unavailable ({type(e).__name__}); using {LOCAL_CSV}")
        path = LOCAL_CSV
    return pd.read_csv(path)


# --------------------------------------------------------------------------- cleaning
def clean(df_raw, verbose=False):
    """Row-level cleaning that needs no statistics learned from data (safe before the split).

    1. drop exact duplicate rows (same Link -> same listing scraped twice)
    2. drop Link (unique URL) and Condition (always "Used")
    3. drop rows that are identical in every remaining column (same car, two URLs)
    4. Price: "Negotiable" -> NaN, everything else -> float
    5. drop rows with Mileage > MAX_MILEAGE
    """
    log = {"raw": len(df_raw)}
    df = df_raw.drop_duplicates()
    log["after exact duplicates"] = len(df)
    df = df.drop(columns=["Link", "Condition"]).drop_duplicates()
    log["after content duplicates"] = len(df)
    df = df.copy()
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df[df["Mileage"] <= MAX_MILEAGE]
    log["after mileage > 1M removed"] = len(df)
    df = df.reset_index(drop=True)
    if verbose:
        for k, v in log.items():
            print(f"{k:<28}{v:>6}")
    return df


def regression_set(df):
    """Rows with a usable price label: not Negotiable and at least MIN_PRICE SAR."""
    return df[df["Price"].notna() & (df["Price"] >= MIN_PRICE)].reset_index(drop=True)


def add_price_feature(df):
    """For classification, Price is an input. Prices under MIN_PRICE are not real prices,
    so they are treated like a missing (negotiable) price."""
    df = df.copy()
    df.loc[df["Price"] < MIN_PRICE, "Price"] = np.nan
    return df


# --------------------------------------------------------------------------- transformers
class EngineSizeImputer(BaseEstimator, TransformerMixin):
    """Repair Engine_Size using what the training split says about each car model.

    * Values under half or over double the training median of the same Make+Type
      (for models with at least `min_rows` training rows) are treated as typos
      (e.g. a Land Cruiser listed at 1.8 L) and set to missing.
    * Missing values are filled with the Make+Type median, falling back to the Make
      median, then the global median.
    * Adds an Engine_imputed flag (1 = value was missing or repaired).

    Learned on the training split only (inside the Pipeline), so no test information leaks.
    """

    def __init__(self, min_rows=5, ratio=2.0):
        self.min_rows = min_rows
        self.ratio = ratio

    def fit(self, X, y=None):
        e = X[["Make", "Type", "Engine_Size"]]
        g = e.groupby(["Make", "Type"])["Engine_Size"]
        self.by_type_ = g.median().dropna().to_dict()
        self.type_rows_ = g.count().to_dict()
        self.by_make_ = e.groupby("Make")["Engine_Size"].median().dropna().to_dict()
        self.global_ = float(e["Engine_Size"].median())
        return self

    def transform(self, X):
        X = X.copy()
        keys = list(zip(X["Make"], X["Type"]))
        ref = np.array([self.by_type_.get(k, np.nan) if self.type_rows_.get(k, 0) >= self.min_rows else np.nan
                        for k in keys], dtype=float)
        eng = X["Engine_Size"].to_numpy(dtype=float, copy=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            bad = (eng / ref > self.ratio) | (eng / ref < 1 / self.ratio)
        eng[bad] = np.nan
        missing = np.isnan(eng)
        X["Engine_imputed"] = missing.astype(int)
        for i in np.flatnonzero(missing):
            mk, tp = keys[i]
            eng[i] = self.by_type_.get((mk, tp), self.by_make_.get(mk, self.global_))
        X["Engine_Size"] = eng
        return X


def make_preprocessor(num_cols, cat_cols, log_cols=("Mileage",), min_frequency=10):
    """ColumnTransformer: median-impute + (log) + scale numerics; impute + one-hot categoricals.

    Rare categories (fewer than `min_frequency` training rows) are merged into one
    "infrequent" column, and unseen categories at prediction time map to it too.
    """
    log_cols = [c for c in num_cols if c in log_cols]
    plain_cols = [c for c in num_cols if c not in log_cols]
    num_plain = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    num_log = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ])
    transformers = [("num", num_plain, plain_cols + ["Engine_imputed"]),
                    ("cat", cat, list(cat_cols))]
    if log_cols:
        transformers.insert(1, ("log", num_log, log_cols))
    return ColumnTransformer(transformers)


def make_pipeline(model, num_cols, cat_cols, log_cols=("Mileage",), min_frequency=10):
    """Full pipeline: Engine_Size imputation -> column preprocessing -> model."""
    return Pipeline([
        ("engine", EngineSizeImputer()),
        ("prep", make_preprocessor(num_cols, cat_cols, log_cols, min_frequency)),
        ("model", model),
    ])
