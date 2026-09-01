# House Price Prediction

A machine learning project that predicts median house values in California districts using the classic California Housing dataset. The notebook covers the full workflow from exploratory data analysis to a tuned, production-ready inference function.

## Dataset

- **File:** `housing.csv`
- **Rows / Columns:** 20,640 rows × 10 columns
- **Target:** `median_house_value`
- **Features:**
  - Numerical: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`
  - Categorical: `ocean_proximity`

> Update the `CSV_PATH` constant at the top of the notebook if you want to point it at a different dataset.

## Project Structure / Workflow

1. **Load Data** – reads the CSV into a pandas DataFrame.
2. **Exploratory Data Analysis (EDA)**
   - Dataset overview (`.info()`, `.describe()`)
   - Missing value analysis (only `total_bedrooms` has missing values, 207 rows)
   - Duplicate row check (none found)
   - Distribution plots for numerical and categorical features
   - Correlation heatmap and correlation with the target
3. **Key Insights from EDA**
   - Target (`median_house_value`) is right-skewed and capped at $500,001
   - `median_income` is the strongest predictor of price
   - High multicollinearity among room/population-related features
4. **Data Preprocessing**
   - Train/test split (80/20, `random_state=42`)
   - Preprocessing pipeline built with `ColumnTransformer`:
     - Numerical: median imputation + `StandardScaler`
     - Categorical (`ocean_proximity`): most-frequent imputation + `OneHotEncoder`
5. **Baseline Model** – `LinearRegression` trained on the preprocessed data, evaluated with RMSE, MAE, and R².
6. **Model Comparison (5-fold Cross-Validation)** – compares:
   - Linear Regression
   - Ridge
   - Lasso
   - Random Forest Regressor
   - Hist Gradient Boosting Regressor

   Models are ranked by CV RMSE to select the best candidate.
7. **Hyperparameter Tuning** – `GridSearchCV` over `HistGradientBoostingRegressor` (the best-performing model), tuning:
   - `learning_rate`
   - `max_depth`
   - `max_leaf_nodes`
   - `min_samples_leaf`
   - `l2_regularization`
8. **Final Model Training & Evaluation** – retrains the best-tuned Hist Gradient Boosting model on the full training set and reports final train/test RMSE, MAE, and R², plus residual diagnostic plots.
9. **Inference Function** – a `predict_house_price(...)` helper that takes raw feature values (including a possibly missing `total_bedrooms`) and returns a single predicted house value using the trained pipeline.

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Usage

1. Place `housing.csv` in the same directory as the notebook (or update `CSV_PATH`).
2. Run all cells in `house_price_prediction.ipynb` top to bottom.
3. Use the `predict_house_price` function at the end of the notebook to score new, single examples, e.g.:

```python
example_pred = predict_house_price(
    model=hgb_best,
    longitude=-122.230,
    latitude=37.880,
    housing_median_age=41,
    total_rooms=880,
    total_bedrooms=129,
    population=322,
    households=126,
    median_income=8.3252,
    ocean_proximity="NEAR BAY"
)
```

## Model

The final model is a **Hist Gradient Boosting Regressor** wrapped in a scikit-learn `Pipeline` (preprocessing + model), tuned via grid search and 5-fold cross-validation for lowest RMSE.

## Notes

- Random seed is fixed (`RANDOM_STATE = 42`) for reproducibility.
- The preprocessing pipeline handles missing values automatically, so raw/unseen data (including missing `total_bedrooms`) can be passed directly to the inference function.
