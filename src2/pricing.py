"""Stage E: myopic pricing replay with common random numbers, five policies."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from data import LABEL, NUM, build_matrices, load, split_frames
from models import GlobalGBM, KNN, KernelNW, Partition

OUT = "perishable_pricing/experiments2"
os.makedirs(OUT, exist_ok=True)
PARAMS = json.load(open("perishable_pricing/data/processed/sim_params.json", encoding="utf-8"))
EPS = {s["sku_id"]: s["elasticity"] for s in PARAMS["skus"]}
KAPPA = 0.12
K_DISP = 12.0
MARGIN = 0.15
DISCOUNTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

d = load()
tr, va, te = split_frames(d)
Xtr, Xva, Xte, _ = build_matrices(tr, va, te)
ytr = tr[LABEL].values
num_off = Xtr.shape[1] - len(NUM)
dmu, dsd = float(tr.discount_rate.mean()), float(tr.discount_rate.std(ddof=0))

# retrain the four selected configurations
gbm = GlobalGBM(n_estimators=400, learning_rate=0.05, num_leaves=31).fit(Xtr, ytr)
knn = KNN(k=20, weights="uniform").fit(Xtr, ytr)
ker = KernelNW(h=0.4, cols=(num_off + 1, num_off + 2)).fit(Xtr, ytr, tr)
par = Partition(["sku_id", "slot_id", "discount_bin"]).fit(tr, ytr)


def with_discount(X, a):
    Z = X.copy()
    Z[:, num_off + 1] = (a - dmu) / dsd
    return Z


def pred(model, fam, X, df):
    if fam == "kernel":
        return model.predict(X, df)
    if fam == "part":
        return model.predict(df)
    return model.predict(X)


def choose(row, Xrow, policy):
    if policy == "logged":
        return float(row.discount_rate)
    if policy == "status_quo":
        return 0.8 if int(row["slot_id"]) >= 6 else 1.0
    cands = [a for a in DISCOUNTS if round(row.list_price * a, 1) >= row.unit_cost * (1 + MARGIN)]
    if not cands:
        return 1.0
    fam = {"myopic_gbm": "gbm", "myopic_knn": "knn",
           "myopic_kernel": "kernel", "myopic_part": "part"}[policy]
    model = {"gbm": gbm, "knn": knn, "kernel": ker, "part": par}[fam]
    best_a, best_v = 1.0, -1e18
    for a in cands:
        Xc = with_discount(Xrow.reshape(1, -1), a)
        dfc = row.to_frame().T.copy()
        dfc["discount_rate"] = a
        dfc["discount_bin"] = str(pd.cut([a], [0, 0.7, 0.85, 1.01], labels=["deep", "mid", "full"])[0])
        mu = float(pred(model, fam, Xc, dfc)[0])
        v = mu * (round(row.list_price * a, 1) - row.unit_cost)
        if v > best_v:
            best_a, best_v = a, v
    return best_a


test = te.reset_index(drop=True)
Xtest = Xte
# common random numbers: one uniform per date-store-sku-slot
key = test[["date", "store_id", "sku_id", "slot_id"]].astype(str).agg("|".join, axis=1)
u = pd.Series(np.random.default_rng(7).random(len(test)), index=key).groupby(level=0).first()

policies = ["logged", "status_quo", "myopic_gbm", "myopic_knn", "myopic_kernel", "myopic_part"]
out = []
detail = []

for pol in policies:
    profit = rev = 0.0
    sold_u = waste_u = prod_u = 0
    n_act = n_stock = 0
    disc_sum = 0.0
    for (date, store, sku), g in test.groupby(["date", "store_id", "sku_id"], sort=False):
        g = g.sort_values("slot_id")
        inv = int(g.iloc[0]["inventory_start"])
        cost = float(g.iloc[0]["unit_cost"])
        listp = float(g.iloc[0]["list_price"])
        eps = EPS[sku]
        for pos, (idx, row) in enumerate(g.iterrows()):
            remain = float(row["shelf_life_remaining_h"])
            expired = inv if remain <= 0 else 0
            avail = inv - expired
            if avail <= 0:
                out.append({"policy": pol, "profit": -cost * expired})
                profit -= cost * expired
                waste_u += expired
                inv = 0
                continue
            a = choose(row, Xtest[idx], pol)
            price = round(listp * a, 1)
            a_log = float(row["discount_rate"])
            latent = float(row["demand_mean_latent"])
            mu = latent * ((a / a_log) ** (-eps)) * (1 + KAPPA * (1 - a)) / (1 + KAPPA * (1 - a_log))
            mu = max(mu, 1e-6)
            uu = float(u.loc[f"{date}|{store}|{sku}|{row['slot_id']}"])
            demand = int(nbinom.ppf(uu, K_DISP, K_DISP / (K_DISP + mu)))
            demand = max(demand, 0)
            sold = min(demand, avail)
            ending = avail - sold
            waste = expired + (ending if pos == len(g) - 1 else 0)
            p = price * sold - cost * sold - cost * waste
            profit += p; rev += price * sold
            sold_u += sold; waste_u += waste
            prod_u += expired + (0 if pos else inv)
            n_act += 1
            n_stock += int(demand > avail)
            disc_sum += a
            inv = ending
    out.append({"policy": pol, "profit": profit})
    detail.append({
        "policy": pol, "profit": round(profit, 1), "revenue": round(rev, 1),
        "margin": round(profit / rev, 4) if rev else None,
        "units_sold": sold_u, "units_waste": waste_u, "waste_rate": round(waste_u / max(prod_u, 1), 4),
        "stockout_rate": round(n_stock / max(n_act, 1), 4),
        "mean_discount": round(disc_sum / max(n_act, 1), 4),
        "n_decisions": n_act,
    })

det = pd.DataFrame(detail)
det.to_csv(f"{OUT}/pricing_results.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(out).groupby("policy")["profit"].sum().to_csv(f"{OUT}/pricing_profit.csv", encoding="utf-8-sig")
json.dump(det.to_dict(orient="records"), open(f"{OUT}/pricing.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(det.to_string(index=False))
