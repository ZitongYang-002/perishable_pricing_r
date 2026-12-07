"""Extract one worked pricing example (predictions at seven discounts)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import CAT, LABEL, NUM, ROOT, build_matrices, fit_encoder, load_valid_decisions, split_frames
from models import GlobalGBM, KNN

OUT = ROOT / "experiments2"
d = load_valid_decisions()
tr, va, te = split_frames(d)
Xtr, Xva, Xte, names = build_matrices(tr, va, te)
num_off = len(names) - len(NUM)
ohe, sc = fit_encoder(tr)
mu_d, sd_d = float(sc.mean_[1]), float(sc.scale_[1])
gbm = GlobalGBM(n_estimators=400, learning_rate=0.05, num_leaves=31).fit(Xtr, tr[LABEL].values)
knn = KNN(k=50, weights="uniform").fit(Xtr, tr[LABEL].values)

row = te[(te.sku_id == "BAG") & (te.slot_id == 2) & (te.store_id == "S1")].iloc[0]
idx = te.index.get_loc(row.name)
cands = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
out = []
for a in cands:
    Z = Xte[idx].reshape(1, -1).copy()
    Z[0, num_off + 1] = (a - mu_d) / sd_d
    out.append({"discount": a, "gbm": round(float(gbm.predict(Z)[0]), 2),
                "knn": round(float(knn.predict(Z)[0]), 2),
                "profit_gbm": round(float(gbm.predict(Z)[0]) * (row.list_price * a - row.unit_cost), 2),
                "profit_knn": round(float(knn.predict(Z)[0]) * (row.list_price * a - row.unit_cost), 2)})
res = {"date": str(row.date), "store": row.store_id, "sku": row.sku_id, "slot": int(row.slot_id),
       "inventory": int(row.inventory_start), "cost": float(row.unit_cost), "list_price": float(row.list_price),
       "actual_discount": float(row.discount_rate), "actual_demand": int(row.demand_realized),
       "candidates": out}
json.dump(res, open(OUT / "mechanism_example.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
