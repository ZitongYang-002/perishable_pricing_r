"""Stage D: model comparison, sensitivity, group errors, sample size, label robustness."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from data import CAT, KEYS, LABEL, NUM, build_matrices, load, metrics, split_frames
from models import GlobalGBM, KNN, KernelNW, Partition

OUT = "perishable_pricing/experiments2"
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{OUT}/tables", exist_ok=True)

d = load()
tr, va, te = split_frames(d)
Xtr, Xva, Xte, feat_names = build_matrices(tr, va, te)
ytr, yva, yte = tr[LABEL].values, va[LABEL].values, te[LABEL].values
num_off = Xtr.shape[1] - len(NUM)
kcols = (num_off + 1, num_off + 2)  # discount_rate, inventory_start

# inventory tertile bins fitted on train
q = tr["inventory_start"].quantile([1 / 3, 2 / 3]).values
for f in (tr, va, te):
    f["inv_bin"] = pd.cut(f["inventory_start"], [-1, q[0], q[1], 1e9], labels=["low", "mid", "high"]).astype(str)

rows = []
best = {}


def _predict(model, family, X, df):
    if family == "kernel":
        return model.predict(X, df)
    if family.startswith("part"):
        return model.predict(df)
    return model.predict(X)


def add(name, family, params, model, fit_df=None, fit_X=None):
    if family in ("gbm", "knn"):
        model.fit(fit_X if fit_X is not None else Xtr, ytr)
    elif family == "kernel":
        model.fit(fit_X, ytr, fit_df)
    else:
        model.fit(fit_df, ytr)
    pv = _predict(model, family, Xva, va)
    mv = metrics(yva, pv)
    pt = _predict(model, family, Xte, te)
    mt = metrics(yte, pt)
    rows.append({"model": name, "family": family, "params": params,
                 "val_MAE": mv["MAE"], "val_WAPE": mv["WAPE"],
                 "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_WAPE": mt["WAPE"]})
    return mv["MAE"], model, pt


# ---------------- global GBM tuning
best_g, best_g_mae = None, 1e18
for leaves in (31, 63):
    m = GlobalGBM(n_estimators=400, learning_rate=0.05, num_leaves=leaves)
    mae, _, _ = add(f"GBM(leaves={leaves})", "gbm", f"leaves={leaves}", m)
    if mae < best_g_mae:
        best_g, best_g_mae, best_g_params = m, mae, f"leaves={leaves}"
best["GBM"] = (best_g, best_g_params)

# ---------------- partitioning variants
part_specs = {
    "PART(sku×slot×weekend)": ["sku_id", "slot_id", "is_weekend"],
    "PART(sku×slot×discount)": ["sku_id", "slot_id", "discount_bin"],
    "PART(sku×slot×inventory)": ["sku_id", "slot_id", "inv_bin"],
}
best_p, best_p_mae = None, 1e18
for name, keys in part_specs.items():
    m = Partition(keys)
    mae, _, _ = add(name, "partition", ";".join(keys), m, fit_df=tr)
    if mae < best_p_mae:
        best_p, best_p_mae, best_p_name = m, mae, name
best["PART"] = (best_p, best_p_name)

# ---------------- kernel bandwidth
best_k, best_k_mae = None, 1e18
for h in (0.05, 0.1, 0.2, 0.4, 0.8):
    m = KernelNW(h=h, cols=kcols)
    mae, _, _ = add(f"KERNEL(h={h})", "kernel", f"h={h}", m, fit_df=tr, fit_X=Xtr)
    if mae < best_k_mae:
        best_k, best_k_mae, best_k_h = m, mae, h
best["KERNEL"] = (best_k, f"h={best_k_h}")

# ---------------- KNN
best_n, best_n_mae = None, 1e18
for k in (5, 10, 20, 50, 100):
    for w in ("uniform", "distance"):
        m = KNN(k=k, weights=w)
        mae, _, _ = add(f"KNN(k={k},{w})", "knn", f"k={k};w={w}", m)
        if mae < best_n_mae:
            best_n, best_n_mae, best_n_params = m, mae, f"k={k};w={w}"
best["KNN"] = (best_n, best_n_params)

res = pd.DataFrame(rows).sort_values("val_MAE")
res.to_csv(f"{OUT}/results_all.csv", index=False, encoding="utf-8-sig")

main = []
for fam, (m, p) in best.items():
    pt = _predict(m, fam.lower(), Xte, te)
    mt = metrics(yte, pt)
    main.append({"model": fam, "config": p, "test_MAE": mt["MAE"],
                 "test_RMSE": mt["RMSE"], "test_WAPE": mt["WAPE"]})
main = pd.DataFrame(main).sort_values("test_MAE")
main.to_csv(f"{OUT}/tables/main_results.csv", index=False, encoding="utf-8-sig")

# ---------------- group errors (global vs best local)
preds = {}
for fam, (m, p) in best.items():
    preds[fam] = np.clip(_predict(m, fam.lower(), Xte, te), 0, None)
best_local = min(["PART", "KERNEL", "KNN"], key=lambda f: main.loc[main.model == f, "test_MAE"].values[0])
grp = []
base = te[["store_id", "sku_id", "slot_id"]].copy()
for fam in ("GBM", best_local):
    base[f"pred_{fam}"] = preds[fam]
for key in ("sku_id", "store_id", "slot_id"):
    for val, g in base.groupby(key):
        for fam in ("GBM", best_local):
            m = metrics(te.loc[g.index, LABEL].values, g[f"pred_{fam}"].values)
            grp.append({"group_by": key, "group": str(val), "model": fam, **m})
pd.DataFrame(grp).to_csv(f"{OUT}/group_errors.csv", index=False, encoding="utf-8-sig")

# ---------------- sensitivity (val_MAE already in results_all)
res[["model", "family", "params", "val_MAE", "test_MAE", "test_WAPE"]].to_csv(
    f"{OUT}/sensitivity.csv", index=False, encoding="utf-8-sig")

# ---------------- sample size
samp = []
cnt = 0
for days in (30, 60, 90, 120):
    sub = tr[tr.date <= sorted(tr.date.unique())[days - 1]].copy()
    idx = tr.index.isin(sub.index)
    Xs, ys, fs = Xtr[idx], ytr[idx], sub
    for fam, (m, p) in best.items():
        import copy
        mm = copy.deepcopy(m)
        if fam in ("GBM", "KNN"):
            mm.fit(Xs, ys)
            pt = mm.predict(Xte)
        elif fam == "KERNEL":
            mm.fit(Xs, ys, fs)
            pt = mm.predict(Xte, te)
        else:
            mm.fit(fs, ys)
            pt = mm.predict(te)
        mt = metrics(yte, pt)
        samp.append({"train_days": days, "n_train": int(len(sub)), "model": fam,
                     "test_MAE": mt["MAE"], "test_WAPE": mt["WAPE"]})
pd.DataFrame(samp).to_csv(f"{OUT}/sample_size.csv", index=False, encoding="utf-8-sig")

# ---------------- label robustness (units_sold)
rob = []
ys_tr, ys_va, ys_te = tr["units_sold"].values, va["units_sold"].values, te["units_sold"].values
import copy
for fam, (m, p) in best.items():
    mm = copy.deepcopy(m)
    if fam in ("GBM", "KNN"):
        mm.fit(Xtr, ys_tr); pt = mm.predict(Xte)
    elif fam == "KERNEL":
        mm.fit(Xtr, ys_tr, tr); pt = mm.predict(Xte, te)
    else:
        mm.fit(tr, ys_tr); pt = mm.predict(te)
    mt = metrics(ys_te, pt)
    rob.append({"label": "units_sold", "model": fam, "test_MAE": mt["MAE"], "test_WAPE": mt["WAPE"]})
pd.DataFrame(rob).to_csv(f"{OUT}/label_robustness.csv", index=False, encoding="utf-8-sig")

summary = {
    "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
    "n_features": int(Xtr.shape[1]),
    "best": {k: {"config": v[1]} for k, v in best.items()},
    "main": main.to_dict(orient="records"),
    "label_mean_train": round(float(ytr.mean()), 3),
    "label_mean_test": round(float(yte.mean()), 3),
}
json.dump(summary, open(f"{OUT}/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(main.to_string(index=False))
print("\nTop-8 by val MAE:\n", res.head(8).to_string(index=False))
print("\nSample size:\n", pd.DataFrame(samp).to_string(index=False))
print("\nLabel robustness:\n", pd.DataFrame(rob).to_string(index=False))
