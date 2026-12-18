"""Model training script for the House Price Prediction project.

Run from the project root:
    python src/train.py

Steps performed:
1. Load data from ``data/housing.csv`` (or fetch via ``load_data.py`` if missing).
2. Select features defined in ``config.SELECTED_FEATURES``.
3. Split into 80% train and 20% test sets (``random_state=42``).
4. Clean missing values (median imputation) and cap extreme feature outliers
   using 1st/99th percentile bounds computed on the training set only (to avoid
   data leakage).
5. Build a scikit-learn Pipeline with ``StandardScaler`` and ``LinearRegression``.
6. Evaluate on the test set with MAE, RMSE, and R^2, print results, and save
   them to ``reports/metrics.txt``.
7. Save the trained pipeline to ``models/house_price_model.joblib``.
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.load_data import load_housing_data


def clean_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing values and cap outliers using training-set statistics only."""
    X_train_clean = X_train.copy()
    X_test_clean = X_test.copy()

    for col in X_train_clean.columns:
        median_val = X_train_clean[col].median()
        X_train_clean[col] = X_train_clean[col].fillna(median_val)
        X_test_clean[col] = X_test_clean[col].fillna(median_val)

        lower = X_train_clean[col].quantile(0.01)
        upper = X_train_clean[col].quantile(0.99)
        X_train_clean[col] = X_train_clean[col].clip(lower=lower, upper=upper)
        X_test_clean[col] = X_test_clean[col].clip(lower=lower, upper=upper)

    return X_train_clean, X_test_clean


def train_and_evaluate() -> dict[str, float]:
    """Train the Linear Regression pipeline, evaluate it, and save artifacts."""
    if config.DATA_PATH.exists():
        df = pd.read_csv(config.DATA_PATH)
    else:
        df = load_housing_data(save_csv=True)

    # Drop rows if the target itself is missing
    df = df.dropna(subset=[config.TARGET_COLUMN]).copy()

    X = df[config.SELECTED_FEATURES]
    y = df[config.TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )

    X_train_clean, X_test_clean = clean_features(X_train, X_test)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train_clean, y_train)

    y_pred = pipeline.predict(X_test_clean)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    # Save trained pipeline
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_PATH)

    # Format and save metrics report
    metrics_text = (
        "House Price Prediction - Model Evaluation Metrics\n"
        "=================================================\n"
        "Model: Pipeline(StandardScaler -> LinearRegression)\n"
        f"Features ({len(config.SELECTED_FEATURES)}): {', '.join(config.SELECTED_FEATURES)}\n"
        f"Train samples: {len(X_train_clean)}\n"
        f"Test samples: {len(X_test_clean)}\n"
        f"Random state: {config.RANDOM_STATE}\n"
        "\n"
        "Test Set Results (target unit = $100,000s):\n"
        f"MAE:  {mae:.4f} (${mae * 100_000:,.0f})\n"
        f"RMSE: {rmse:.4f} (${rmse * 100_000:,.0f})\n"
        f"R2:   {r2:.4f}\n"
    )

    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(metrics_text, encoding="utf-8")

    print(metrics_text)
    print(f"Saved trained model pipeline to: {config.MODEL_PATH}")
    print(f"Saved evaluation metrics to:     {config.METRICS_PATH}")

    return {"mae": mae, "rmse": rmse, "r2": r2}


if __name__ == "__main__":
    train_and_evaluate()
