# California House Price Prediction

End-to-end supervised machine learning project predicting district-level `median_house_value` in California. The workflow covers stratified sampling, geospatial feature extraction via K-Means RBF similarity, outlier filtering, benchmarking 14 regression algorithms, and multi-stage hyperparameter tuning with `RandomizedSearchCV`.

## Key Results (Final Selected Model: Tuned `LGBMRegressor`)

| Metric | Value (USD) |
| :--- | :---: |
| **Train RMSE** | `$25,705.80` |
| **Validation (CV) RMSE** | `$39,645.81` |
| **Test RMSE** | `$40,201.28` |
| **95% Confidence Interval (Test RMSE)** | `$38,447.11 – $41,882.05` |

> **Why `LGBMRegressor (Search 3)` instead of `Search 1`?** Although `LGBM - Search 1` achieved a slightly lower raw test RMSE (`$39,513.85`), its train RMSE dropped to `$8,927.29`, indicating severe overfitting. `Search 3` (`$26,115.50` train / `$39,843.92` test during selection) offered a much healthier generalization gap and outperformed a `VotingRegressor` ensemble combining LightGBM and Gradient Boosting.

## Visual Highlights

### Geographic Distribution of Housing Prices & Population
![California Housing Prices Map](images/housing_prices_map.png)

### Geospatial Feature Extraction (K-Means Gaussian RBF Similarity)
![Cluster Similarity Map](images/cluster_similarity_map.png)

## Modeling & Feature Engineering Pipeline

1. **Dataset & Stratified Split:** 20,640 California districts with 10 attributes (`total_bedrooms` contains 207 missing values; target `median_house_value` is capped at `$500,001`). Split using **stratified sampling** across 5 `median_income` strata, reducing maximum sampling error from `-5.06%` (random split) to `0.36%`.
2. **Preprocessing & Outlier Handling:** Missing values imputed via `SimpleImputer` (median for numeric, most frequent for categorical); outliers filtered using `IsolationForest`; `ocean_proximity` encoded with `OneHotEncoder`; features standardized via `StandardScaler`.
3. **Skewness Transformations:**
   - **Log transform:** `population`, `median_income`
   - **Square-root transform:** `total_bedrooms`, `total_rooms`, `households`
4. **Feature Engineering & Geospatial Extraction:**
   - Ratio features: `bedrooms_ratio` (`r = -0.260`), `room_per_house` (`r = 0.146`), `people_per_house` (`r = -0.022`)
   - Spatial cluster similarity features (`ClusterSimilarity` with K-Means + Gaussian RBF kernel), with `n_clusters` tuned jointly inside the Scikit-learn `Pipeline` (`34` clusters in the final model).

## Model Comparison

### Top Baseline Models (Default Hyperparameters, out of 14 Tested)

| Model | Train RMSE | Test RMSE |
| :--- | :---: | :---: |
| `CatBoostRegressor` | `$31,112.00` | `$43,340.58` |
| `LGBMRegressor` | `$36,205.16` | `$44,890.33` |
| `RandomForestRegressor` | `$16,955.44` | `$46,836.06` |
| `XGBRegressor` | `$23,787.18` | `$46,969.28` |
| `GradientBoostingRegressor` | `$47,789.77` | `$50,816.83` |
| `LinearRegression` *(linear baseline)* | `$66,688.93` | `$74,814.18` |

### Hyperparameter Tuning Summary (3-Fold `RandomizedSearchCV`)

| Tuned Candidate | Best CV RMSE | Train RMSE | Test RMSE | Decision |
| :--- | :---: | :---: | :---: | :--- |
| `LGBMRegressor` (Search 3) | `$40,406.52` | `$26,115.50` | `$39,843.92` | **Selected** |
| `LGBMRegressor` (Search 1) | `$40,160.54` | `$8,927.29` | `$39,513.85` | Rejected (severe overfitting) |
| `XGBRegressor` (Search 1 — `dart`) | `$41,078.85` | `$22,582.15` | `$40,678.07` | Runner-up |
| `GradientBoostingRegressor` (Search 1) | `$41,064.83` | `$29,296.03` | `$40,806.40` | Tested in `VotingRegressor` |
| `CatBoostRegressor` (Search 2) | `$41,275.04` | `$27,903.79` | `$41,036.32` | Runner-up |
| `RandomForestRegressor` (Search 1) | `$51,757.99` | — | — | Dropped |

## Project Structure

```text
house-price-prediction/
├── data/
│   └── housing.csv                            # California housing dataset (20,640 rows)
├── images/
│   ├── california.png                         # Base map overlay
│   ├── housing_prices_map.png                 # Geographic price & population distribution
│   └── cluster_similarity_map.png             # Geospatial RBF cluster centers
├── models/
│   └── lightgbm_regression_final_model.pkl    # Serialized final pipeline (joblib, 4.39 MB)
├── notebooks/
│   ├── main.ipynb                             # Complete end-to-end workflow & evaluation
│   └── preparation_notebooks/                 # Modular step-by-step development notebooks
├── requirements.txt                           # Core Python dependencies
├── LICENSE
└── README.md
```

## How to Run

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/enescatagan/house-price-prediction.git
   cd house-price-prediction
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch Jupyter and run the main notebook:**
   ```bash
   jupyter notebook notebooks/main.ipynb
   ```

> **Note:** Full `RandomizedSearchCV` runs across all 5 model families take significant time depending on CPU cores. The final trained pipeline is already exported to `models/lightgbm_regression_final_model.pkl`.

## Future Improvements

- Extract the preprocessing pipeline and custom `ClusterSimilarity` transformer into modular `src/` Python scripts (`train.py`, `predict.py`) so the saved `.pkl` can be loaded cleanly outside the notebook.
- Add SHAP feature importance analysis and residual error diagnostics (especially around the `$500,001` capped ceiling).
- Evaluate log-target transformation (`TransformedTargetRegressor`) and spatial cross-validation to further reduce overfitting.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.