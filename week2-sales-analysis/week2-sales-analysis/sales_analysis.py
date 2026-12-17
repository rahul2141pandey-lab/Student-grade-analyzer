# %% [markdown]
# # Week 2: Sales Data Analysis Using Python
# Tools: Python, Google Colab, Pandas, NumPy, Matplotlib
#
# Objectives:
# 1. Import and clean sales data with Pandas (handle missing values).
# 2. Combine multiple monthly CSV files.
# 3. Analyse monthly sales, top-selling products and sales by city.
# 4. Create charts with Matplotlib.

# %%
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# In Colab, upload the CSVs (or mount Drive) and set DATA_DIR accordingly.
DATA_DIR = "data"
CHART_DIR = "charts"
os.makedirs(CHART_DIR, exist_ok=True)

# %% [markdown]
# ## 1. Combine multiple CSV files

# %%
csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "sales_*.csv")))
print("Files found:", [os.path.basename(f) for f in csv_files])

frames = []
for path in csv_files:
    part = pd.read_csv(path)
    part["source_file"] = os.path.basename(path)
    frames.append(part)

raw = pd.concat(frames, ignore_index=True)
print("Combined shape:", raw.shape)
raw.head()

# %% [markdown]
# ## 2. Inspect and clean the data

# %%
print("Missing values per column:")
print(raw.isna().sum())

# %%
df = raw.copy()

# Dates: convert text to real datetimes and derive a month column
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
df = df.dropna(subset=["order_date"])
df["month"] = df["order_date"].dt.to_period("M").astype(str)

# Product is essential for every analysis, so rows without it are dropped
df = df.dropna(subset=["product"])

# City missing -> label it explicitly rather than guessing
df["city"] = df["city"].fillna("Unknown")

# Quantity missing -> median quantity (a whole number of units)
df["quantity"] = df["quantity"].fillna(df["quantity"].median()).astype(int)

# Unit price missing -> median price of that same product across all files
product_median_price = df.groupby("product")["unit_price"].transform("median")
df["unit_price"] = df["unit_price"].fillna(product_median_price)

# Sanity checks
assert df.isna().sum().sum() == 0, "Still missing values after cleaning"
assert (df["quantity"] > 0).all(), "Found non-positive quantities"

print("Rows before cleaning:", len(raw))
print("Rows after cleaning: ", len(df))

# %% [markdown]
# ## 3. Feature: revenue

# %%
df["revenue"] = df["quantity"] * df["unit_price"]
df[["order_date", "product", "city", "quantity", "unit_price", "revenue"]].head()

# %% [markdown]
# ## 4. Monthly sales analysis (with NumPy for growth rates)

# %%
monthly = (
    df.groupby("month")
      .agg(orders=("order_id", "count"),
           units=("quantity", "sum"),
           revenue=("revenue", "sum"))
      .reset_index()
)

# Month-over-month growth using NumPy
rev = monthly["revenue"].to_numpy(dtype=float)
growth = np.full_like(rev, np.nan)
growth[1:] = (rev[1:] - rev[:-1]) / rev[:-1] * 100
monthly["mom_growth_pct"] = np.round(growth, 2)

monthly

# %% [markdown]
# ## 5. Top-selling products

# %%
top_products = (
    df.groupby("product")
      .agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
      .sort_values("revenue", ascending=False)
      .reset_index()
)
top_products

# %% [markdown]
# ## 6. Sales by city

# %%
city_sales = (
    df.groupby("city")["revenue"]
      .sum()
      .sort_values(ascending=False)
      .reset_index()
)
city_sales

# %% [markdown]
# ## 7. Charts with Matplotlib

# %%
# Chart 1: Monthly revenue trend
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(monthly["month"], monthly["revenue"] / 1e5, marker="o", linewidth=2)
ax.set_title("Monthly Revenue (2026)")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (lakh INR)")
ax.grid(alpha=0.3)
for x, y in zip(monthly["month"], monthly["revenue"] / 1e5):
    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "01_monthly_revenue.png"), dpi=150)
plt.show()

# %%
# Chart 2: Top products by revenue
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top_products["product"][::-1], top_products["revenue"][::-1] / 1e5)
ax.set_title("Top-Selling Products by Revenue")
ax.set_xlabel("Revenue (lakh INR)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "02_top_products.png"), dpi=150)
plt.show()

# %%
# Chart 3: Sales by city
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(city_sales["city"], city_sales["revenue"] / 1e5)
ax.set_title("Sales by City")
ax.set_ylabel("Revenue (lakh INR)")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "03_sales_by_city.png"), dpi=150)
plt.show()

# %% [markdown]
# ## 8. Key insights (fill in after running)
# - Best-selling month:
# - Highest-revenue product:
# - Top city:
# - Month with biggest growth / drop:

# %%
best_month = monthly.loc[monthly["revenue"].idxmax(), "month"]
top_product = top_products.iloc[0]["product"]
top_city = city_sales.iloc[0]["city"]
print(f"Best month by revenue : {best_month}")
print(f"Top product by revenue: {top_product}")
print(f"Top city by revenue   : {top_city}")
