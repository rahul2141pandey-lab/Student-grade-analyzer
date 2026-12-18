"""Central configuration for the House Price Prediction project.

Keeping feature names, file paths, and UI input bounds in one file ensures
that model training, prediction, and the Streamlit app stay completely aligned.
"""

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.txt"
EDA_SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.md"

# Target and train/test split settings
TARGET_COLUMN = "MedHouseVal"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Selected features based on EDA (Pearson correlation + Random Forest importance).
# Both training (src/train.py), inference (src/predict.py), and UI (app.py)
# read from this exact list so feature ordering never drifts.
SELECTED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveOccup",
    "Latitude",
    "Longitude",
]

# Sensible UI bounds and defaults derived from the California Housing dataset
# (raw min/max for bounded fields, 1st-99th percentile range for skewed fields,
# and dataset medians as defaults).
FEATURE_SPECS = {
    "MedInc": {
        "label": "Median Income (in $10,000s)",
        "help": "Median household income in the block group (e.g., 3.5 = $35,000).",
        "min": 0.50,
        "max": 15.00,
        "default": 3.54,
        "step": 0.10,
    },
    "HouseAge": {
        "label": "Median House Age (years)",
        "help": "Median age of houses in the block group (1 to 52 years).",
        "min": 1.0,
        "max": 52.0,
        "default": 29.0,
        "step": 1.0,
    },
    "AveRooms": {
        "label": "Average Rooms per Household",
        "help": "Average number of total rooms per household (dataset median: 5.23).",
        "min": 1.00,
        "max": 12.00,
        "default": 5.23,
        "step": 0.10,
    },
    "AveOccup": {
        "label": "Average Occupants per Household",
        "help": "Average number of people living per household (dataset median: 2.82).",
        "min": 1.00,
        "max": 8.00,
        "default": 2.82,
        "step": 0.10,
    },
    "Latitude": {
        "label": "Latitude",
        "help": "Geographic latitude in California (32.54 South to 41.95 North).",
        "min": 32.54,
        "max": 41.95,
        "default": 34.26,
        "step": 0.05,
    },
    "Longitude": {
        "label": "Longitude",
        "help": "Geographic longitude in California (-124.35 West to -114.31 East).",
        "min": -124.35,
        "max": -114.31,
        "default": -118.49,
        "step": 0.05,
    },
}
