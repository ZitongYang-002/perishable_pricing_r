"""Profile the two real bakery datasets; dump JSON used by the paper and simulator."""
import json
import numpy as np
import pandas as pd

FR = "perishable_pricing/data/raw/french_bakery.csv"
ST = "perishable_pricing/data/raw/store_daily.csv"
OUT = "perishable_pricing/data/processed/raw_profile.json"

prof = {}

# ---------------- French bakery transaction log ----------------
fr = pd.read_csv(FR)
fr["datetime"] = pd.to_datetime(fr["datetime"])
fr["date"] = fr["datetime"].dt.date
fr["hour"] = fr["datetime"].dt.hour
fr["dow"] = fr["datetime"].dt.dayofweek
fr["revenue"] = fr["quantity"] * fr["unit_price"]

prof["fr_rows"] = int(len(fr))
prof["fr_date_min"] = str(fr["datetime"].min())
prof["fr_date_max"] = str(fr["datetime"].max())
prof["fr_days"] = int(fr["date"].nunique())
prof["fr_tickets"] = int(fr["ticket_number"].nunique())
prof["fr_skus"] = int(fr["article"].nunique())
prof["fr_units"] = float(fr["quantity"].sum())
prof["fr_revenue"] = float(fr["revenue"].sum())
prof["fr_price_median"] = float(fr["unit_price"].median())
prof["fr_price_p10"] = float(fr["unit_price"].quantile(0.1))
prof["fr_price_p90"] = float(fr["unit_price"].quantile(0.9))
prof["fr_items_per_ticket"] = float(len(fr) / fr["ticket_number"].nunique())

# hourly share of units (trading window)
hour = fr.groupby("hour")["quantity"].sum()
prof["fr_hour_units"] = {int(k): float(v) for k, v in hour.items()}
trading = hour[(hour.index >= 6) & (hour.index <= 21)]
prof["fr_hour_share_trading"] = {int(k): float(v / trading.sum()) for k, v in trading.items()}

# weekday share
dow = fr.groupby("dow")["quantity"].sum()
prof["fr_dow_share"] = {int(k): float(v / dow.sum()) for k, v in dow.items()}

# top SKUs by units
top = fr.groupby("article")["quantity"].sum().sort_values(ascending=False)
prof["fr_top_skus"] = {str(k): float(v) for k, v in top.head(12).items()}
prof["fr_top12_share"] = float(top.head(12).sum() / top.sum())

# daily basket size
daily = fr.groupby("date").agg(units=("quantity", "sum"), tickets=("ticket_number", "nunique"))
prof["fr_daily_units_mean"] = float(daily["units"].mean())
prof["fr_daily_units_std"] = float(daily["units"].std())
prof["fr_daily_units_p10"] = float(daily["units"].quantile(0.1))
prof["fr_daily_units_p90"] = float(daily["units"].quantile(0.9))

# ---------------- Store-level daily sales + waste ----------------
st = pd.read_csv(ST)
st["date"] = pd.to_datetime(st["date"])
st["produced"] = st["sales_qntty"] + st["waste"]
st["waste_rate"] = st["waste"] / st["produced"].replace(0, np.nan)

prof["st_rows"] = int(len(st))
prof["st_date_min"] = str(st["date"].min().date())
prof["st_date_max"] = str(st["date"].max().date())
prof["st_days"] = int(st["date"].nunique())
prof["st_skus"] = int(st["item_id"].nunique())
prof["st_stores"] = int(st["store_name"].nunique())
prof["st_units_sold"] = float(st["sales_qntty"].sum())
prof["st_units_waste"] = float(st["waste"].sum())
prof["st_waste_rate"] = float(st["waste"].sum() / st["produced"].sum())
prof["st_negative_waste"] = int((st["waste"] < 0).sum())

by_sku = st.groupby(["item_id", "name"]).agg(
    days=("date", "nunique"),
    sales_mean=("sales_qntty", "mean"),
    sales_std=("sales_qntty", "std"),
    waste_mean=("waste", "mean"),
    waste_rate=("waste_rate", "mean"),
    price=("unit_price", "mean"),
).reset_index()
prof["st_by_sku"] = by_sku.round(4).to_dict(orient="records")

by_store = st.groupby("store_name").agg(
    sales_mean=("sales_qntty", "mean"),
    waste_rate=("waste_rate", "mean"),
    units=("sales_qntty", "sum"),
).reset_index()
prof["st_by_store"] = by_store.round(4).to_dict(orient="records")

# coefficient of variation of daily demand per SKU (demand uncertainty evidence)
cv = st.groupby("item_id")["sales_qntty"].agg(["mean", "std"])
cv["cv"] = cv["std"] / cv["mean"]
prof["st_cv_mean"] = float(cv["cv"].mean())
prof["st_cv_by_sku"] = {int(k): float(v) for k, v in cv["cv"].items()}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(prof, f, ensure_ascii=False, indent=2)

print(json.dumps({k: v for k, v in prof.items() if not isinstance(v, (dict, list))}, indent=2))
print("\nby SKU:\n", by_sku.round(3).to_string())
print("\nby store:\n", by_store.round(3).to_string())
print("\nhour share:", {k: round(v, 3) for k, v in prof["fr_hour_share_trading"].items()})
print("dow share:", {k: round(v, 3) for k, v in prof["fr_dow_share"].items()})
print("top12 share:", round(prof["fr_top12_share"], 3))
print("top skus:", {k: int(v) for k, v in list(prof["fr_top_skus"].items())[:8]})
