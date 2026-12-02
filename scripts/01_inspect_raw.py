"""Inspect the two downloaded bakery datasets and print a structural report."""
import pandas as pd

FR = "perishable_pricing/data/raw/french_bakery.csv"
ST = "perishable_pricing/data/raw/store_daily.csv"

for name, path in [("french_bakery", FR), ("store_daily", ST)]:
    df = pd.read_csv(path)
    print("=" * 70)
    print(name, "shape:", df.shape)
    print("columns:", list(df.columns))
    print("\nhead:\n", df.head(3).to_string())
    print("\ndtypes:\n", df.dtypes.to_string())
    print("\nnulls:", df.isna().sum().to_dict())
    print("\nnunique:", {c: int(df[c].nunique(dropna=True)) for c in df.columns})
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            print(f"  sample {c}:", df[c].dropna().unique()[:6])
    print()
