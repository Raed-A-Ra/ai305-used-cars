"""Shared loading, cleaning and preprocessing for the AI305 used-cars project.

The notebooks and the API import from here, so every rule is written once.
"""
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CSV_NAME = "UsedCarsSA_Unclean_EN.csv"
LOCAL_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", CSV_NAME)

MAX_MILEAGE = 1_000_000   # km: above this the mileage is impossible
MIN_PRICE = 5_000         # SAR: below this the "price" is a down payment or placeholder

NUM_COLS = ["Year", "Mileage", "Engine_Size"]
CAT_COLS = ["Make", "Type", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Region"]


# ----------------------------------------------------------------------------- loading
def load_raw():
    """Download the dataset with kagglehub; use the copy in data/ if Kaggle can't be reached."""
    try:
        import kagglehub
        path = os.path.join(kagglehub.dataset_download("turkibintalib/saudi-arabia-used-cars-dataset"), CSV_NAME)
    except Exception as e:
        print(f"kagglehub failed ({type(e).__name__}), using {LOCAL_CSV}")
        path = LOCAL_CSV
    return pd.read_csv(path)


# ----------------------------------------------------------------------------- cleaning (before the split)
def clean(df_raw):
    """Fixed rules that learn nothing from the data, so they are safe before the split."""
    df = df_raw.drop_duplicates()                                   # same listing scraped twice
    df = df.drop(columns=["Link", "Condition"]).drop_duplicates()   # same car posted with two links
    df = df.copy()
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")       # "Negotiable" -> NaN
    df = df[df["Mileage"] <= MAX_MILEAGE]                           # impossible mileage
    return df.reset_index(drop=True)


def regression_set(df):
    """Rows with a real price: not negotiable and at least MIN_PRICE SAR."""
    return df[df["Price"] >= MIN_PRICE].reset_index(drop=True)


# ----------------------------------------------------------------------------- engine size (after the split)
def _model(df):
    """Make + Type, because some model names (e.g. 'Other', 'GS') exist under several makes."""
    return df["Make"] + " " + df["Type"]


def engine_medians(train):
    """Learn the typical engine size of every car model from the TRAIN set only."""
    model = _model(train)
    return {
        "by_model": train.groupby(model)["Engine_Size"].median().dropna().to_dict(),
        "rows_by_model": train.groupby(model)["Engine_Size"].count().to_dict(),
        "by_make": train.groupby("Make")["Engine_Size"].median().dropna().to_dict(),
        "overall": float(train["Engine_Size"].median()),
    }


def fix_engine_size(df, medians):
    """1) An engine under half or over double its model's typical size is a typo -> missing.
       2) Fill missing sizes with the model's median, else the make's, else the overall median."""
    df = df.copy()
    model = _model(df)
    typical = model.map(medians["by_model"])
    enough_rows = model.map(medians["rows_by_model"]).fillna(0) >= 5      # trust the median only with 5+ cars
    ratio = df["Engine_Size"] / typical
    df.loc[enough_rows & ((ratio < 0.5) | (ratio > 2)), "Engine_Size"] = np.nan
    df["Engine_Size"] = (df["Engine_Size"].fillna(typical)
                         .fillna(df["Make"].map(medians["by_make"]))
                         .fillna(medians["overall"]))
    return df


# ----------------------------------------------------------------------------- model pipeline
def make_pipeline(model, num_cols, cat_cols, log_cols=("Mileage",), oversample=False):
    """Numbers: fill missing with the median, log the skewed ones, scale.
       Categories: fill missing with 'Missing', one-hot encode (categories with < 10 train rows are merged).
       oversample=True copies minority-class rows before the model (training folds only), for the MLP."""
    log_cols = [c for c in num_cols if c in log_cols]
    plain_cols = [c for c in num_cols if c not in log_cols]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), plain_cols),
        ("log", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("log", FunctionTransformer(np.log1p)),
                          ("scale", StandardScaler())]), log_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                                   sparse_output=False))]), list(cat_cols)),
    ])
    if oversample:
        from imblearn.over_sampling import RandomOverSampler
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline([("prep", prep), ("oversample", RandomOverSampler(random_state=RANDOM_STATE)),
                            ("model", model)])
    return Pipeline([("prep", prep), ("model", model)])
