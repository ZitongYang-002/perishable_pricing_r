"""Data pipeline for assignment 2: load, filter, encode, split (no leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV = "perishable_pricing/data/processed/bakery_pricing_log.csv"
LABEL = "demand_realized"
CAT = ["store_id", "sku_id", "category", "slot_id", "weekday", "weather"]
NUM = ["list_price", "discount_rate", "inventory_start", "shelf_life_remaining_h"]
KEYS = ["date", "store_id", "sku_id", "slot_id"]


def load() -> pd.DataFrame:
    d = pd.read_csv(CSV, encoding="utf-8-sig")
    d = d[d.action_valid == 1].copy()
    d["slot_id"] = d["slot_id"].astype(str)
    d["weekday"] = d["weekday"].astype(str)
    d["discount_bin"] = pd.cut(
        d["discount_rate"], bins=[0, 0.7, 0.85, 1.01], labels=["deep", "mid", "full"], right=True
    ).astype(str)
    return d


def split_frames(d: pd.DataFrame):
    return d[d.split == "train"].copy(), d[d.split == "val"].copy(), d[d.split == "test"].copy()


def build_matrices(tr, va, te):
    """One-hot + standardisation fitted on train only."""
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(tr[CAT])
    sc = StandardScaler().fit(tr[NUM])

    def make(df):
        X = np.hstack([ohe.transform(df[CAT]), sc.transform(df[NUM])])
        return X

    return make(tr), make(va), make(te), list(ohe.get_feature_names_out(CAT)) + NUM


def metrics(y, yhat):
    y = np.asarray(y, float)
    yhat = np.clip(np.asarray(yhat, float), 0, None)
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(y))
    wape = float(np.sum(np.abs(err)) / denom) if denom > 0 else float("nan")
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "WAPE": round(wape, 4)}
