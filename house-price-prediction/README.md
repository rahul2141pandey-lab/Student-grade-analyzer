# California House Price Prediction

An end-to-end machine learning project that predicts median house prices in California districts from key property and geographic features. The workflow covers automated dataset loading with a CSV fallback, exploratory data analysis and outlier cleaning, centralized feature selection, a scikit-learn `StandardScaler` + `LinearRegression` training pipeline, a validated prediction module, and an interactive Streamlit web application.

## Dataset Source

- **Dataset:** California Housing dataset (1990 U.S. Census block-group data), loaded via `sklearn.datasets.fetch_california_housing(as_frame=True)` and saved locally to `data/housing.csv`.
- **Size:** 20,640 rows and 9 columns (8 numeric features + target `MedHouseVal`, measured in `$100,000`s).
- **Selected Features (`config.py`):** `MedInc`, `HouseAge`, `AveRooms`, `AveOccup`, `Latitude`, `Longitude`.

## Setup & Usage

1. **Create and activate a virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Load data and run EDA (optional, outputs already saved)**

   ```bash
   python src/load_data.py
   python notebooks/eda.py
   ```

4. **Train the model**

   ```bash
   python src/train.py
   ```

5. **Run a quick CLI prediction**

   ```bash
   python src/predict.py
   ```

6. **Run the Streamlit web app**

   ```bash
   streamlit run app.py
   ```

## Model Results

Evaluated on an 80/20 train/test split (`16,512` train samples / `4,128` test samples, `random_state=42`) using a `Pipeline(StandardScaler -> LinearRegression)` with training-set median imputation and `[1%, 99%]` outlier capping (from `reports/metrics.txt`):

| Metric | Value (in `$100,000`s) | Dollar Equivalent |
| :--- | :---: | :---: |
| **MAE** | `0.5015` | `~$50,153` |
| **RMSE** | `0.6829` | `~$68,289` |
| **R²** | `0.6441` | — |

## Project Structure

```text
house-price-prediction/
├── data/
│   └── housing.csv                 # Saved California Housing dataset
├── notebooks/
│   └── eda.py                      # Data cleaning, correlation & RF importance, plots
├── src/
│   ├── __init__.py
│   ├── load_data.py                # Dataset loader with CSV fallback
│   ├── train.py                    # Train/test split, scaling + LinearRegression pipeline
│   └── predict.py                  # Validated prediction function and CLI demo
├── models/
│   └── house_price_model.joblib    # Saved scikit-learn Pipeline (scaler + model)
├── reports/
│   ├── eda_summary.md              # Key findings from exploratory analysis
│   ├── metrics.txt                 # Saved test-set evaluation metrics
│   ├── target_distribution.png     # Target histogram & KDE
│   ├── correlation_heatmap.png     # Feature correlation heatmap
│   └── top_features_scatter.png    # Top 4 features vs MedHouseVal scatter plots
├── app.py                          # Streamlit web UI
├── config.py                       # Centralized paths, features, and UI input bounds
├── requirements.txt                # Pinned Python dependencies
├── .gitignore                      # Ignores .venv, __pycache__, etc.
└── README.md                       # Project documentation
```

## Future Improvements

- **Tree-based / Ensemble Models:** Try `RandomForestRegressor`, `GradientBoostingRegressor`, or `HistGradientBoostingRegressor` to capture non-linear geographic patterns (`Latitude` and `Longitude`) and improve $R^2$ above Linear Regression.
- **Feature Engineering:** Add domain features such as rooms per bedroom (`AveRooms / AveBedrms`) or distance to major California metro centers (San Francisco, Los Angeles, San Diego).
- **Cross-Validation & Hyperparameter Tuning:** Use `cross_val_score` or `GridSearchCV` for more robust model selection.
- **Target Capping Handling:** Experiment with handling the `$500,000+` (`MedHouseVal == 5.00001`) census cap separately.
