# Exploratory Data Analysis (EDA) Summary

## 1. Dataset Overview
- **Rows:** 20,640
- **Columns:** 9 (8 numeric features + 1 target `MedHouseVal`)
- **Missing values:** 0
- **Duplicate rows:** 0
- **Target unit:** `MedHouseVal` is median house value in **$100,000s** (mean: 2.069, median: 1.797, max: 5.000).

## 2. Data Cleaning & Outlier Strategy
- **Missing values:** Median imputation is applied to numeric columns as a safeguard (0 missing values were present in the raw dataset).
- **Outliers:** Features such as `AveRooms`, `AveBedrms`, `Population`, and `AveOccup` have extreme right-tail values in a few census blocks. To prevent extreme values from distorting Linear Regression without discarding data, predictor features are capped (winsorized) at the **1st and 99th percentiles**.
- **Target cap observation:** About **4.81%** of records hit the census ceiling at `MedHouseVal >= 5.0` ($500,000+), creating a visible spike at the upper end of the target distribution.

## 3. Feature Importance & Correlations
### Pearson Correlation with `MedHouseVal` (after outlier capping)
| Feature | Correlation |
| :--- | :---: |
| `MedInc` | +0.6964 |
| `AveRooms` | +0.2947 |
| `AveOccup` | -0.2745 |
| `Latitude` | -0.1428 |
| `HouseAge` | +0.1059 |
| `AveBedrms` | -0.0994 |
| `Longitude` | -0.0460 |
| `Population` | -0.0289 |

### Quick Random Forest Feature Importance
| Feature | Importance |
| :--- | :---: |
| `MedInc` | 0.5198 |
| `AveOccup` | 0.1357 |
| `Longitude` | 0.0935 |
| `Latitude` | 0.0934 |
| `HouseAge` | 0.0534 |
| `AveRooms` | 0.0444 |
| `Population` | 0.0307 |
| `AveBedrms` | 0.0292 |

## 4. Key Findings
1. **`MedInc` (Median Income)** is by far the strongest linear predictor of house prices (`r = +0.6964`).
2. **`AveRooms`**, **`HouseAge`**, and **`AveOccup`** show meaningful relationships once extreme census-block outliers are capped.
3. **`Latitude` and `Longitude`** carry strong geographic signal in non-linear models (such as Random Forest), reflecting coastal California price premiums even though their standalone linear correlation is modest.
4. **Recommended feature set for Linear Regression:** Selecting the top 6 features (`MedInc`, `AveRooms`, `Latitude`, `HouseAge`, `AveOccup`, `Longitude`) captures both income/property characteristics and location while keeping the UI clean and intuitive.

## 5. Generated Visualizations
- `reports/target_distribution.png`
- `reports/correlation_heatmap.png`
- `reports/top_features_scatter.png`
