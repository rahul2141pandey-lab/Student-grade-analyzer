"""
Generates three monthly sales CSV files (Jan, Feb, Mar 2026) with realistic
problems: missing cities, prices, and quantities, so the cleaning step
has real work to do.

Replace these with a real public dataset (e.g. Kaggle "Superstore Sales")
if your teacher or the brief asks for one.
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)

PRODUCTS = {
    "Laptop": (55000, "Electronics"),
    "Smartphone": (25000, "Electronics"),
    "Headphones": (2500, "Accessories"),
    "Backpack": (1500, "Accessories"),
    "Office Chair": (8000, "Furniture"),
    "Desk Lamp": (1200, "Furniture"),
    "Notebook": (150, "Stationery"),
    "Pen Pack": (120, "Stationery"),
}
CITIES = ["Ludhiana", "Amritsar", "Jalandhar", "Delhi", "Mumbai",
          "Bengaluru", "Chennai", "Pune"]

# Slightly different sales volume per month so the trend is visible
MONTHS = {"2026-01": 220, "2026-02": 190, "2026-03": 260}

for month, n_rows in MONTHS.items():
    names = list(PRODUCTS)
    rows = []
    for i in range(n_rows):
        product = rng.choice(names)
        base_price, category = PRODUCTS[product]
        price = round(base_price * rng.uniform(0.9, 1.1), 2)
        rows.append({
            "order_id": f"{month.replace('-', '')}{i:04d}",
            "order_date": f"{month}-{rng.integers(1, 29):02d}",
            "product": product,
            "category": category,
            "city": rng.choice(CITIES),
            "quantity": int(rng.integers(1, 6)),
            "unit_price": price,
        })
    df = pd.DataFrame(rows)

    # Inject missing values (about 4-6% per column)
    for col in ["city", "quantity", "unit_price"]:
        mask = rng.random(len(df)) < 0.05
        df.loc[mask, col] = np.nan

    df.to_csv(os.path.join(OUT_DIR, f"sales_{month}.csv"), index=False)
    print(f"Wrote sales_{month}.csv with {len(df)} rows")
