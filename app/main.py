"""AI305 used-cars API: serves the best regression model (price) and the best
classification model (gear type).

Run locally:   uvicorn app.main:app --reload
Interactive docs: http://localhost:8000/docs
"""
import json
import logging
import os
import sys
import time
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.prep import fix_engine_size

# The saved pipelines contain EngineSizeImputer from src/prep.py, so the project root
# must be importable when the models are unpickled.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MODEL_DIR = os.path.join(ROOT, "models")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cars-api")


# --------------------------------------------------------------------------- models
def load(name):
    model = joblib.load(os.path.join(MODEL_DIR, f"{name}.joblib"))
    with open(os.path.join(MODEL_DIR, f"{name}.json")) as f:
        meta = json.load(f)
    log.info("loaded %s: %s", name, meta["model"])
    return model, meta


price_model, price_meta = load("best_regressor")
gear_model, gear_meta = load("best_classifier_gear_type")


def known_categories(pipeline):
    """Categories each one-hot column learned in training, minus the ones merged as 'infrequent'."""
    ct = pipeline.named_steps["prep"]
    onehot = ct.named_transformers_["cat"].named_steps["onehot"]
    cols = next(c for name, _, c in ct.transformers_ if name == "cat")
    infrequent = onehot.infrequent_categories_
    out = {}
    for col, cats, rare in zip(cols, onehot.categories_, infrequent):
        rare = set() if rare is None else set(rare)
        out[col] = {c for c in cats if c not in rare and c != "Missing"}
    return out


PRICE_KNOWN = known_categories(price_model)
GEAR_KNOWN = known_categories(gear_model)


def frame(row, medians):
    """One car -> one-row table, with the engine size repaired and filled exactly as in training."""
    df = pd.DataFrame([row])
    df["Engine_Size"] = df["Engine_Size"].astype(float)
    return fix_engine_size(df, medians)


def category_warnings(row, known):
    return [f"{col}='{row[col]}' was not seen (or was rare) in training; it is treated as 'other', "
            f"so the prediction is less reliable."
            for col, cats in known.items() if row.get(col) is not None and row[col] not in cats]


# --------------------------------------------------------------------------- input schemas
class CarBase(BaseModel):
    Make: str = Field(examples=["Toyota"])
    Type: str = Field(description="Car model name, as on syarah.com", examples=["Camry"])
    Year: int = Field(ge=1900, le=2025, examples=[2018])
    Origin: Optional[Literal["Saudi", "Gulf Arabic", "Other"]] = Field(default=None, examples=["Saudi"])
    Color: str = Field(examples=["White"])
    Options: Optional[Literal["Standard", "Semi Full", "Full"]] = Field(default=None, examples=["Full"])
    Engine_Size: Optional[float] = Field(default=None, gt=0, le=10, description="Litres; leave empty if unknown",
                                         examples=[2.5])
    Fuel_Type: Literal["Gas", "Diesel", "Hybrid"] = Field(examples=["Gas"])
    Mileage: int = Field(ge=0, le=1_000_000, description="Kilometres", examples=[90000])
    Region: str = Field(examples=["Riyadh"])


class PriceRequest(CarBase):
    Gear_Type: Optional[Literal["Automatic", "Manual"]] = Field(default=None, examples=["Automatic"])


class GearRequest(CarBase):
    Price: Optional[float] = Field(default=None, ge=0, description="SAR; leave empty if negotiable",
                                   examples=[75000])
    Negotiable: bool = Field(default=False, examples=[False])


class PriceResponse(BaseModel):
    predicted_price_sar: float
    typical_range_sar: list[float]
    model: str
    warnings: list[str]


class GearResponse(BaseModel):
    predicted_gear_type: str
    probabilities: dict[str, float]
    model: str
    warnings: list[str]


# --------------------------------------------------------------------------- app
app = FastAPI(
    title="Saudi used cars - AI305 project API",
    description="Predict a used car's price (best regression model) and its gear type "
                "(best classification model). Trained on the syarah.com dataset.",
    version="1.0",
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
             (time.perf_counter() - t0) * 1000)
    return response


@app.get("/")
def health():
    """Check that the service is up and see which models it serves."""
    return {
        "status": "ok",
        "routes": {"POST /predict/price": price_meta["model"], "POST /predict/gear": gear_meta["model"]},
        "price_model_test_metrics": price_meta["test_metrics"],
        "gear_model_test_metrics": {k: gear_meta["test_metrics"][k]
                                    for k in ("accuracy", "F1 (macro)", "Manual recall", "Manual precision")},
    }


@app.post("/predict/price", response_model=PriceResponse)
def predict_price(car: PriceRequest):
    """Predict the asking price in SAR (best regression model: SVR on log-price)."""
    row = car.model_dump()
    X = frame(row, price_meta["engine_medians"])[price_meta["features"]]
    price = float(np.exp(price_model.predict(X))[0])      # the model predicts log(Price)
    err = price_meta.get("median_abs_pct_error", 12.0) / 100
    warnings = category_warnings(row, PRICE_KNOWN)
    if car.Engine_Size is None:
        warnings.append("Engine_Size missing: filled with the typical size for this model.")
    log.info("price: %s %s %s -> %.0f SAR", car.Make, car.Type, car.Year, price)
    return PriceResponse(
        predicted_price_sar=round(price, -2),
        typical_range_sar=[round(price * (1 - err), -2), round(price * (1 + err), -2)],
        model=price_meta["model"],
        warnings=warnings,
    )


@app.post("/predict/gear", response_model=GearResponse)
def predict_gear(car: GearRequest):
    """Predict Automatic vs Manual (best classification model: Random Forest)."""
    row = car.model_dump()
    row["Negotiable"] = int(row["Negotiable"])
    warnings = category_warnings(row, GEAR_KNOWN)
    if row["Negotiable"] or row["Price"] is None or row["Price"] < 5000:
        row["Price"] = None   # same rule as training: no real price -> missing
        if car.Price is not None and car.Price < 5000:
            warnings.append("Price below 5,000 SAR is not a real car price; it was ignored.")
    X = frame(row, gear_meta["engine_medians"])[gear_meta["features"]].astype({"Price": float})
    proba = gear_model.predict_proba(X)[0]
    probs = {c: round(float(p), 3) for c, p in zip(gear_model.classes_, proba)}
    pred = str(gear_model.predict(X)[0])
    log.info("gear: %s %s %s -> %s %s", car.Make, car.Type, car.Year, pred, probs)
    return GearResponse(predicted_gear_type=pred, probabilities=probs, model=gear_meta["model"], warnings=warnings)
