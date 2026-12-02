"""Validate the synthetic log: structure, accounting, calibration, elasticity recovery."""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

CSV = "perishable_pricing/data/processed/bakery_pricing_log.csv"
PROF = "perishable_pricing/data/processed/raw_profile.json"
PARAMS = "perishable_pricing/data/processed/sim_params.json"
OUTDIR = "perishable_pricing/data/processed/tables"
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(CSV, encoding="utf-8-sig")
prof = json.load(open(PROF, encoding="utf-8"))
params = json.load(open(PARAMS, encoding="utf-8"))

res = {}

# ---------------------------------------------------------------- structure
res["rows"] = int(len(df))
res["columns"] = int(df.shape[1])
res["missing_cells"] = int(df.isna().sum().sum())
res["duplicate_keys"] = int(df.duplicated(["date", "store_id", "sku_id", "slot_id"]).sum())
res["store_day_sku_groups"] = int(df.groupby(["date", "store_id", "sku_id"]).ngroups)
res["rows_per_group_min"] = int(df.groupby(["date", "store_id", "sku_id"]).size().min())
res["rows_per_group_max"] = int(df.groupby(["date", "store_id", "sku_id"]).size().max())
res["date_min"], res["date_max"] = str(df.date.min()), str(df.date.max())
res["split_counts"] = df.split.value_counts().to_dict()

# ---------------------------------------------------------------- accounting
produced = df.loc[df.slot_id == 1, "inventory_start"].sum()
res["units_produced"] = int(produced)
res["units_sold"] = int(df.units_sold.sum())
res["units_waste"] = int(df.waste_units.sum())
res["units_expired"] = int(df.expired_units.sum())
res["accounting_gap"] = int(produced - df.units_sold.sum() - df.waste_units.sum())
res["waste_rate"] = round(float(df.waste_units.sum() / produced), 4)
res["revenue"] = round(float(df.revenue.sum()), 2)
res["profit"] = round(float(df.profit.sum()), 2)
res["gross_margin"] = round(float(df.profit.sum() / df.revenue.sum()), 4)
res["sell_through"] = round(float(df.units_sold.sum() / produced), 4)

valid = df[df.action_valid == 1]
res["valid_action_rows"] = int(len(valid))
res["action_valid_share"] = round(float(df.action_valid.mean()), 4)
res["stockout_rate_valid"] = round(float(valid.stockout_flag.mean()), 4)
res["censored_rate_valid"] = round(float(valid.censored_flag.mean()), 4)
res["fill_rate"] = round(float(valid.units_sold.sum() / (valid.units_sold.sum() + valid.lost_sales.sum())), 4)

# ---------------------------------------------------------------- discount profile
disc = valid.discount_rate.value_counts(normalize=True).sort_index()
res["discount_distribution"] = {f"{k:.1f}": round(float(v), 4) for k, v in disc.items()}
slot_disc = valid.groupby("slot_id").agg(
    mean_discount=("discount_rate", "mean"),
    mean_shelf_left=("shelf_life_remaining_h", "mean"),
    sales_share=("units_sold", lambda s: s.sum()),
)
slot_disc["sales_share"] = slot_disc["sales_share"] / slot_disc["sales_share"].sum()
res["slot_mean_discount"] = {int(k): round(float(v), 4) for k, v in slot_disc.mean_discount.items()}

# ---------------------------------------------------------------- SKU summary
sku = df.groupby(["sku_id", "sku_name", "category", "shelf_life_hours", "list_price"]).agg(
    rows=("date", "size"),
    produced=("inventory_start", lambda s: s[df.loc[s.index, "slot_id"] == 1].sum()),
    sold=("units_sold", "sum"),
    waste=("waste_units", "sum"),
    revenue=("revenue", "sum"),
    profit=("profit", "sum"),
    mean_discount=("discount_rate", lambda s: s[df.loc[s.index, "action_valid"] == 1].mean()),
    stockout=("stockout_flag", lambda s: s[df.loc[s.index, "action_valid"] == 1].mean()),
).reset_index()
sku["waste_rate"] = (sku.waste / sku.produced).round(4)
sku["margin"] = (sku.profit / sku.revenue).round(4)
sku["daily_sales"] = (sku.sold / 360).round(1)
sku.round(4).to_csv(f"{OUTDIR}/sku_summary.csv", index=False, encoding="utf-8-sig")
res["sku_table"] = sku.round(3).to_dict(orient="records")

# ---------------------------------------------------------------- calibration vs real data
# real shares are 2-hour blocks: [7,8], [9,10], ..., [19,20]
BLOCKS = [[7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20]]
emp = np.array([sum(prof["fr_hour_share_trading"].get(str(h), 0.0) for h in blk) for blk in BLOCKS])
emp = emp / emp.sum()
sim_share = slot_disc.sales_share.values
res["slot_share_real"] = [round(float(x), 4) for x in emp]
res["slot_share_target"] = [s["demand_share"] for s in params["slots"]]
res["slot_share_sim"] = [round(float(x), 4) for x in sim_share]
res["slot_share_corr"] = round(float(np.corrcoef(emp, sim_share)[0, 1]), 4)
res["slot_share_L1"] = round(float(np.abs(emp - sim_share).sum()), 4)
res["real_waste_rate"] = round(float(prof["st_waste_rate"]), 4)
res["real_daily_cv"] = round(float(prof["st_cv_mean"]), 4)

# daily demand CV in simulation
daily = df.groupby(["date", "store_id", "sku_id"])["units_sold"].sum().reset_index()
cv = daily.groupby(["store_id", "sku_id"])["units_sold"].agg(["mean", "std"])
cv["cv"] = cv["std"] / cv["mean"]
res["sim_daily_cv_mean"] = round(float(cv["cv"].mean()), 4)

# ---------------------------------------------------------------- elasticity recovery
def ols(y, X, names):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = resid @ resid / (n - k)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / ss_tot
    idx = {nm: i for i, nm in enumerate(names)}
    return beta, se, r2, idx

def design(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols, names = [np.ones(len(d))], ["const"]
    cols.append(np.log(d.price.values)); names.append("log_price")
    cols.append(np.log1p(d.demand_forecast.values)); names.append("log_forecast")
    for sku in sorted(d.sku_id.unique())[1:]:
        cols.append((d.sku_id.values == sku).astype(float)); names.append(f"sku_{sku}")
    cols.append((d.store_id.values == "S2").astype(float)); names.append("store_S2")
    for s in sorted(d.slot_id.unique())[1:]:
        cols.append((d.slot_id.values == s).astype(float)); names.append(f"slot_{s}")
    for w in ["cloudy", "rainy"]:
        cols.append((d.weather.values == w).astype(float)); names.append(f"weather_{w}")
    for wd in sorted(d.weekday.unique())[1:]:
        cols.append((d.weekday.values == wd).astype(float)); names.append(f"dow_{wd}")
    return np.column_stack(cols), names

for target in ["demand_realized", "units_sold"]:
    d = valid.copy()
    y = np.log1p(d[target].values)
    X, names = design(d)
    beta, se, r2, idx = ols(y, X, names)
    res[f"elasticity_{target}"] = round(float(beta[idx["log_price"]]), 3)
    res[f"elasticity_{target}_se"] = round(float(se[idx["log_price"]]), 3)
    res[f"r2_{target}"] = round(float(r2), 3)

ep_vals, ep_w = [], []
for s in params["skus"]:
    ep_vals.append(s["elasticity"]); ep_w.append(s["base_daily_demand"])
res["design_elasticity_weighted"] = round(float(np.average(ep_vals, weights=ep_w)), 3)

# ---------------------------------------------------------------- split stability
stab = df.groupby("split").agg(
    rows=("date", "size"),
    mean_demand=("demand_realized", "mean"),
    mean_discount=("discount_rate", "mean"),
    waste_rate=("waste_units", lambda s: s.sum()),
    sold=("units_sold", "sum"),
).reset_index()
stab["waste_rate"] = (stab.waste_rate / df.groupby("split").apply(
    lambda g: g.loc[g.slot_id == 1, "inventory_start"].sum(), include_groups=False).values).round(4)
res["split_stability"] = stab.round(4).to_dict(orient="records")

# ---------------------------------------------------------------- data dictionary
DICT = [
    ("date", "营业日期", "2024-03-01 至 2024-08-27", "索引"),
    ("split", "时间划分", "train/val/test 前120/30/30天", "划分"),
    ("store_id", "门店编号", "S1/S2", "键"),
    ("sku_id", "商品编码", "8 个 SKU", "键"),
    ("sku_name", "商品名称", "中文名", "展示"),
    ("category", "品类", "面包/酥点/三明治/蛋糕", "分组"),
    ("shelf_life_hours", "总保质期(小时)", "8-48", "状态"),
    ("slot_id", "决策时段", "1-7，每段 2 小时", "状态"),
    ("slot_start/slot_end", "时段起止钟点", "07:00-21:00", "展示"),
    ("weekday", "星期", "1=周一", "状态"),
    ("is_weekend", "周末标记", "0/1", "状态"),
    ("weather", "天气", "sunny/cloudy/rainy", "状态"),
    ("temperature_c", "气温(摄氏度)", "月均+噪声；不参与需求生成", "展示"),
    ("list_price", "原价(元)", "价签价", "状态"),
    ("unit_cost", "单位成本(元)", "原价×成本率", "参数"),
    ("discount_rate", "折扣率(动作)", "1.0/0.9/.../0.4", "动作"),
    ("price", "成交价(元)", "原价×折扣，保留1位", "动作结果"),
    ("action_valid", "动作是否有效", "无可售库存的时段为0（含空库存与到期整批下架）", "掩码"),
    ("inventory_start", "时段初库存(件)", "含当段将过期部分", "状态"),
    ("shelf_life_remaining_h", "剩余保质期(小时)", "时段初计；单批次下由(SKU,时段)决定", "状态"),
    ("expired_units", "当段过期下架(件)", "硬约束", "诊断"),
    ("demand_mean_latent", "需求期望(件)", "仅在决策时段取值；过期时段记0", "仅诊断，禁止作特征"),
    ("demand_realized", "潜在需求(件)", "未截断", "仅诊断/评估，禁止作特征"),
    ("units_sold", "实际销量(件)", "min(需求,可售)", "标签"),
    ("lost_sales", "缺货损失(件)", "需求-可售", "仅评估，禁止作特征"),
    ("ending_inventory", "时段末库存(件)", "结转下段", "状态"),
    ("waste_units", "当段报废(件)", "过期+日末剩余", "诊断"),
    ("revenue", "当段收入(元)", "price×units_sold", "结果"),
    ("cogs", "售出成本(元)", "unit_cost×units_sold", "结果"),
    ("waste_cost", "报废成本(元)", "unit_cost×waste_units", "结果"),
    ("profit", "当段利润(元)", "收入-售出成本-报废成本", "结果"),
    ("stockout_flag", "售罄标记", "可售>0 且末库存=0", "诊断"),
    ("censored_flag", "需求截断标记", "需求>可售", "诊断"),
    ("demand_forecast", "需求预测(件)", "决策前可得；前日扩展均值，首日用先验", "状态特征"),
    ("action_prob", "行为策略概率", "含15%探索，可行档归一", "评估"),
    ("heuristic_action", "启发式档位", "0-6；-1表示无决策", "评估"),
    ("daily_shock", "当日共同需求冲击", "对数正态，不可观测异质性", "仅评估"),
]
pd.DataFrame(DICT, columns=["字段", "含义", "取值/说明", "用途"]).to_csv(
    f"{OUTDIR}/data_dictionary.csv", index=False, encoding="utf-8-sig")

slot_disc.round(4).to_csv(f"{OUTDIR}/slot_profile.csv", encoding="utf-8-sig")

with open("perishable_pricing/data/processed/sim_validation.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2, default=str)

print(json.dumps({k: v for k, v in res.items() if k not in ("sku_table", "split_stability")},
                 ensure_ascii=False, indent=2))
print("\nSKU summary:\n", sku.round(3).to_string())
print("\nSlot profile:\n", slot_disc.round(3).to_string())
print("\nSplit stability:\n", stab.round(3).to_string())
