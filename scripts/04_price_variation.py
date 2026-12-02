"""Test whether the real datasets contain price variation (needed to identify elasticity)."""
import json
import pandas as pd

fr = pd.read_csv("perishable_pricing/data/raw/french_bakery.csv")
fr["datetime"] = pd.to_datetime(fr["datetime"])
fr["hour"] = fr["datetime"].dt.hour
fr["date"] = fr["datetime"].dt.date

st = pd.read_csv("perishable_pricing/data/raw/store_daily.csv")

out = {}

# per-SKU price variation in the transaction log
g = fr.groupby("article")["unit_price"].agg(["nunique", "mean", "std", "min", "max", "count"])
g["cv"] = g["std"] / g["mean"]
g = g.sort_values("count", ascending=False)
out["fr_sku_price_nunique_median"] = float(g["nunique"].median())
out["fr_share_sku_single_price"] = float((g["nunique"] == 1).mean())
out["fr_share_sku_price_cv_below_1pct"] = float((g["cv"].fillna(0) < 0.01).mean())

# for the 5 best-selling SKUs, show price points
top5 = g.head(5).index.tolist()
out["fr_top5_price_points"] = {
    sku: sorted(fr.loc[fr["article"] == sku, "unit_price"].unique().tolist())[:8] for sku in top5
}

# is there a time-of-day discount? compare mean price by hour for the flagship baguette
sku = "TRADITIONAL BAGUETTE"
sub = fr[(fr["article"] == sku) & (fr["hour"].between(6, 20))]
hourly = sub.groupby("hour")["unit_price"].mean()
out["fr_baguette_price_by_hour"] = {int(k): round(float(v), 3) for k, v in hourly.items()}

# store-level data: price per SKU
out["st_price_per_sku_nunique"] = st.groupby("item_id")["unit_price"].nunique().to_dict()

print(json.dumps(out, ensure_ascii=False, indent=2))
with open("perishable_pricing/data/processed/price_variation.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("\nTop-10 SKU price stats:")
print(g.head(10).round(3).to_string())
