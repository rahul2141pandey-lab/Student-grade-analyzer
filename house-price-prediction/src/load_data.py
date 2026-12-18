"""Data loading utility for the House Price Prediction project.

Loads the California Housing dataset via scikit-learn and saves a local copy
at ``data/housing.csv``. If fetching from scikit-learn fails (for example, when
offline), it falls back to reading ``data/housing.csv`` or explains how to
download it manually.
"""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_california_housing


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"


def load_housing_data(save_csv: bool = True) -> pd.DataFrame:
    """Load the California Housing dataset as a pandas DataFrame.

    Parameters
    ----------
    save_csv : bool, default=True
        Whether to save a local CSV copy to ``data/housing.csv`` after fetching.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the 8 housing features and the target column
        ``MedHouseVal`` (median house value in hundreds of thousands of dollars).
    """
    try:
        dataset = fetch_california_housing(as_frame=True)
        df = dataset.frame.copy()

        if save_csv:
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
            print(f"Saved California Housing dataset to {DATA_PATH}")

        return df

    except Exception as exc:
        print(f"Could not fetch dataset via scikit-learn: {exc}")
        if DATA_PATH.exists():
            print(f"Loading fallback dataset from {DATA_PATH}")
            return pd.read_csv(DATA_PATH)

        fallback_instructions = (
            f"Fallback CSV not found at {DATA_PATH}.\n"
            "How to download manually:\n"
            "1. Download the California Housing dataset CSV (for example, from "
            "Kaggle: 'camnugent/california-housing-prices' or StatLib / OpenML).\n"
            "2. Ensure the columns match scikit-learn's California Housing schema:\n"
            "   MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, "
            "Latitude, Longitude, MedHouseVal\n"
            f"3. Save the file to: {DATA_PATH}"
        )
        raise FileNotFoundError(fallback_instructions) from exc


if __name__ == "__main__":
    housing_df = load_housing_data(save_csv=True)
    print(f"Dataset loaded successfully! Shape: {housing_df.shape}")
    print("\nFirst 5 rows:")
    print(housing_df.head())
