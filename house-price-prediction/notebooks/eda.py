"""Exploratory Data Analysis (EDA) and Data Cleaning for California Housing.

Run this script from the project root:
    python notebooks/eda.py

It inspects the dataset, applies a documented missing-value and outlier
cleaning strategy, ranks feature importance, generates EDA plots in
``reports/``, and writes a markdown summary to ``reports/eda_summary.md``.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend so plots save cleanly
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.load_data import load_housing_data

DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
TARGET_COL = "MedHouseVal"


def inspect_data(df: pd.DataFrame) -> dict:
    """Inspect shape, column data types, missing values, and basic stats."""
    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("Data types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    missing = df.isnull().sum()
    print(missing)

    print("\nBasic statistics (raw data):")
    stats = df.describe().T
    print(stats[["count", "mean", "std", "min", "50%", "max"]].round(3))

    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing_total": int(missing.sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Handle missing values and extreme outliers with a documented strategy.

    Strategy:
    1. Missing values: Impute any numeric missing values with the column median
       (robust to skewed distributions).
    2. Outliers: In the California Housing census-block data, features like
       ``AveRooms``, ``AveBedrms``, ``Population``, and ``AveOccup`` contain
       extreme right-tail outliers (e.g., > 100 rooms/occupants per household)
       that distort linear models. We cap (winsorize) predictor features at
       the 1st and 99th percentiles instead of dropping rows, preserving all
       20,640 districts while preventing extreme values from skewing regression.
    """
    cleaned = df.copy()

    # Step 1: Median imputation for any missing values
    missing_before = int(cleaned.isnull().sum().sum())
    for col in cleaned.columns:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Step 2: Winsorize (cap) extreme outliers in predictor columns at 1% / 99%
    feature_cols = [col for col in cleaned.columns if col != TARGET_COL]
    capped_counts = {}
    for col in feature_cols:
        lower = cleaned[col].quantile(0.01)
        upper = cleaned[col].quantile(0.99)
        outliers_count = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
        capped_counts[col] = outliers_count
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)

    print("\n" + "=" * 60)
    print("2. DATA CLEANING SUMMARY")
    print("=" * 60)
    print(f"Missing values imputed (median strategy): {missing_before}")
    print("Outliers capped at [1st, 99th] percentile per feature:")
    for col, count in capped_counts.items():
        print(f"  - {col}: {count} values capped")

    return cleaned, {
        "missing_before": missing_before,
        "capped_counts": capped_counts,
    }


def analyze_features(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Rank features using correlation with target and Random Forest importance."""
    corr_with_target = (
        df.corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=abs, ascending=False)
    )

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    rf_importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )

    print("\n" + "=" * 60)
    print("3. FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    print("Pearson correlation with MedHouseVal (sorted by |correlation|):")
    print(corr_with_target.round(4))
    print("\nQuick Random Forest feature importances:")
    print(rf_importance.round(4))

    return corr_with_target, rf_importance


def create_plots(df: pd.DataFrame, top_features: list[str]) -> None:
    """Create and save EDA visualizations in reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[TARGET_COL], bins=40, kde=True, color="#2b6cb0", ax=ax)
    ax.set_title("Distribution of Median House Value (Target)")
    ax.set_xlabel("MedHouseVal ($100,000s)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    corr_matrix = df.corr(numeric_only=True)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Scatter plots of top features vs price
    n_plots = len(top_features)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes_flat = axes.flatten()
    sample_df = df.sample(n=min(3000, len(df)), random_state=42)

    for idx in range(4):
        ax = axes_flat[idx]
        if idx < n_plots:
            feat = top_features[idx]
            sns.scatterplot(
                data=sample_df,
                x=feat,
                y=TARGET_COL,
                alpha=0.35,
                s=20,
                color="#2f855a",
                ax=ax,
            )
            ax.set_title(f"{feat} vs {TARGET_COL}")
            ax.set_ylabel("MedHouseVal ($100,000s)")
        else:
            ax.axis("off")

    fig.suptitle("Top Features vs Median House Value (3,000-row sample)", y=1.02)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "top_features_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved EDA plots to reports/:")
    print("  - target_distribution.png")
    print("  - correlation_heatmap.png")
    print("  - top_features_scatter.png")


def write_summary(
    overview: dict,
    cleaning: dict,
    corr_with_target: pd.Series,
    rf_importance: pd.Series,
    df_clean: pd.DataFrame,
) -> None:
    """Write a short markdown summary of EDA findings to reports/eda_summary.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    capped_target_share = float((df_clean[TARGET_COL] >= 5.0).mean() * 100)

    corr_lines = "\n".join(
        f"| `{feat}` | {val:+.4f} |" for feat, val in corr_with_target.items()
    )
    rf_lines = "\n".join(
        f"| `{feat}` | {val:.4f} |" for feat, val in rf_importance.items()
    )

    summary = f"""# Exploratory Data Analysis (EDA) Summary

## 1. Dataset Overview
- **Rows:** {overview['rows']:,}
- **Columns:** {overview['cols']} (8 numeric features + 1 target `MedHouseVal`)
- **Missing values:** {overview['missing_total']}
- **Duplicate rows:** {overview['duplicates']}
- **Target unit:** `MedHouseVal` is median house value in **$100,000s** (mean: {df_clean[TARGET_COL].mean():.3f}, median: {df_clean[TARGET_COL].median():.3f}, max: {df_clean[TARGET_COL].max():.3f}).

## 2. Data Cleaning & Outlier Strategy
- **Missing values:** Median imputation is applied to numeric columns as a safeguard (0 missing values were present in the raw dataset).
- **Outliers:** Features such as `AveRooms`, `AveBedrms`, `Population`, and `AveOccup` have extreme right-tail values in a few census blocks. To prevent extreme values from distorting Linear Regression without discarding data, predictor features are capped (winsorized) at the **1st and 99th percentiles**.
- **Target cap observation:** About **{capped_target_share:.2f}%** of records hit the census ceiling at `MedHouseVal >= 5.0` ($500,000+), creating a visible spike at the upper end of the target distribution.

## 3. Feature Importance & Correlations
### Pearson Correlation with `MedHouseVal` (after outlier capping)
| Feature | Correlation |
| :--- | :---: |
{corr_lines}

### Quick Random Forest Feature Importance
| Feature | Importance |
| :--- | :---: |
{rf_lines}

## 4. Key Findings
1. **`MedInc` (Median Income)** is by far the strongest linear predictor of house prices (`r = {corr_with_target['MedInc']:+.4f}`).
2. **`AveRooms`**, **`HouseAge`**, and **`AveOccup`** show meaningful relationships once extreme census-block outliers are capped.
3. **`Latitude` and `Longitude`** carry strong geographic signal in non-linear models (such as Random Forest), reflecting coastal California price premiums even though their standalone linear correlation is modest.
4. **Recommended feature set for Linear Regression:** Selecting the top 6 features (`MedInc`, `AveRooms`, `Latitude`, `HouseAge`, `AveOccup`, `Longitude`) captures both income/property characteristics and location while keeping the UI clean and intuitive.

## 5. Generated Visualizations
- `reports/target_distribution.png`
- `reports/correlation_heatmap.png`
- `reports/top_features_scatter.png`
"""
    summary_path = REPORTS_DIR / "eda_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"Saved EDA markdown summary to {summary_path}")


def main() -> None:
    """Run the full EDA and cleaning workflow."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = load_housing_data(save_csv=True)

    overview = inspect_data(df)
    df_clean, cleaning = clean_data(df)
    corr_with_target, rf_importance = analyze_features(df_clean)

    top_4_features = list(corr_with_target.index[:4])
    create_plots(df_clean, top_4_features)
    write_summary(overview, cleaning, corr_with_target, rf_importance, df_clean)


if __name__ == "__main__":
    main()
