"""Prediction module for the House Price Prediction project.

Provides ``load_model`` and ``predict_price(features: dict) -> float`` for
validated single-house price predictions, plus a CLI demo when run directly:
    python src/predict.py
"""

import math
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_model(model_path: Path = config.MODEL_PATH) -> Any:
    """Load and return the saved scikit-learn Pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run 'python src/train.py' first to train and save the model."
        )
    return joblib.load(model_path)


def validate_features(features: dict[str, Any]) -> pd.DataFrame:
    """Validate an input feature dictionary and return a 1-row DataFrame.

    Raises
    ------
    TypeError
        If ``features`` is not a dictionary or contains non-numeric values.
    ValueError
        If any required feature is missing, NaN/infinite, or outside sensible bounds.
    """
    if not isinstance(features, dict):
        raise TypeError("features must be provided as a dictionary.")

    missing = [feat for feat in config.SELECTED_FEATURES if feat not in features]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}")

    ordered_row: dict[str, float] = {}
    for feat in config.SELECTED_FEATURES:
        raw_value = features[feat]
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise TypeError(f"Feature '{feat}' must be a number, got {type(raw_value).__name__}.")

        val = float(raw_value)
        if not math.isfinite(val):
            raise ValueError(f"Feature '{feat}' must be a finite number, got {raw_value}.")

        spec = config.FEATURE_SPECS[feat]
        if val < spec["min"] or val > spec["max"]:
            raise ValueError(
                f"Feature '{feat}' value {val} is outside the expected range "
                f"[{spec['min']}, {spec['max']}]."
            )

        ordered_row[feat] = val

    return pd.DataFrame([ordered_row], columns=config.SELECTED_FEATURES)


def predict_price(features: dict[str, Any], model: Any = None) -> float:
    """Predict house price in US dollars from a dictionary of property features.

    Parameters
    ----------
    features : dict
        Mapping of feature names in ``config.SELECTED_FEATURES`` to numeric values.
    model : optional
        Pre-loaded scikit-learn pipeline. If ``None``, the model is loaded from
        ``config.MODEL_PATH``.

    Returns
    -------
    float
        Predicted median house price in US dollars (e.g., 254320.50).
        Note: The California Housing target ``MedHouseVal`` is measured in
        $100,000 units, so the raw prediction is multiplied by 100,000.
    """
    input_df = validate_features(features)
    loaded_model = model if model is not None else load_model()
    raw_prediction = float(loaded_model.predict(input_df)[0])
    # Clamp at 0 to avoid unrealistic negative prices on extreme boundary inputs
    return max(0.0, raw_prediction * 100_000.0)


if __name__ == "__main__":
    sample_house = {
        "MedInc": 4.5,
        "HouseAge": 25.0,
        "AveRooms": 5.8,
        "AveOccup": 2.9,
        "Latitude": 34.05,
        "Longitude": -118.25,
    }

    predicted_usd = predict_price(sample_house)
    print("Sample House Features:")
    for key, value in sample_house.items():
        print(f"  - {key}: {value}")
    print(f"\nPredicted House Price: ${predicted_usd:,.2f}")
