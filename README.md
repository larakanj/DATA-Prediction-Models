# Machine Learning Coursework

This repository contains my code for the data science challenge where the goal is to build the best possible regression model to predict the target variable `outcome`.

## Project Structure

- **CW1_train.csv** – Training dataset (10,000 rows, 31 columns).
- **CW1_test.csv** – Test dataset (1,000 rows, 30 columns; target values withheld).
- **data_preprocessing.py** – Contains functions for:
  - Data loading and integrity checks.
  - Merging rare categories (or optionally skipping this step).
  - Filtering out rows with invalid values.
  - Winsorizing extreme values.
  - Log-transforming skewed features.
  - Engineering new features (e.g., `volume`, `carat_depth`, `carat_log_volume`).
  - Encoding categorical variables (one-hot or ordinal).
  - Scaling continuous features.
- **model_training.py** – Evaluates several regression models (Linear models, SVR, ensemble methods, MLP, and CatBoost) using grid search and 5-fold cross-validation.
- **selected_model.py** – Retrains the final selected model (CatBoost) on the full training data after applying rare-category merging, then preprocesses the test set to generate predictions. The final submission file is saved as `CW1_submission_k23085345.csv`.

## Data Exploration (EDA) and Preprocessing

### Exploratory Data Analysis (EDA)
The EDA was performed to gain insights that directly guided preprocessing:
- **Data Loading and Inspection:**
  - Loaded the dataset and printed its shape, first five rows, and info.
  - Verified that there were no missing values or duplicates.
- **Descriptive Statistics & Visualizations:**
  - Displayed descriptive statistics for all numeric features.
  - Generated histograms for key features (`outcome`, `carat`, `price`) and a log-scaled histogram for `price`.
  - Produced boxplots (for `outcome` and for `carat` grouped by `cut` and `clarity`) to identify outliers.
  - Created scatterplots (e.g., `carat` vs. `price` colored by `cut`) and pairplots to observe relationships.
  - Built a correlation heatmap which revealed that `depth` has the strongest linear relationship with `outcome` (≈ 0.41) while many synthetic features (labeled `a#` or `b#`) showed lower correlations.
- **Categorical Data:**
  - Checked data types for categorical features (`cut`, `color`, `clarity`) and noted that none had extremely rare classes.

### Preprocessing
Insights from the EDA directly motivated the preprocessing steps:
- **Filtering:**
  - Removed rows where dimensions (`x, y, z`) fell outside (0,15) or where `price`, `depth`, or `table` were non-positive.
- **Winsorization:**
  - Capped extreme values (e.g., a suspicious `y` value of 58.9) at the 99.5th percentile.
- **Log Transformations:**
  - Applied log transformations to `price` and `carat` to reduce skewness, creating `price_log` and `carat_log`.
- **Feature Engineering:**
  - Created new features:
    - `volume` = $x \times y \times z$ (captures overall size).
    - `carat_depth` = `carat` $\times$ `depth` (explores interactions between weight and depth).
    - `carat_log_volume` = `carat_log` $\times$ `volume` (addresses non-linear relationships).
- **Categorical Encoding:**
  - Experimented with both one-hot and ordinal encoding.
  - Merged categories with fewer than 50 occurrences into an `Other` category to reduce noise.
- **Scaling:**
  - Standardized continuous features (excluding the target and binary columns) using `StandardScaler` to improve model convergence.

## Model Selection

I evaluated several models to capture both linear and non-linear relationships, comparing their performance using grid search and 5-fold cross-validation:

- **Models Evaluated:**
  - **Linear Models (Ridge, Lasso, ElasticNet):**  
    *Used as baselines for simple linear associations; they are easy to interpret and train quickly.*
  - **SVR:**  
    *Chosen for its kernel-based approach, which can model non-linear patterns.*
  - **Ensemble Methods (Random Forest, XGBoost, LightGBM):**  
    *These models are known for robustness and capturing complex feature interactions.*
  - **Neural Networks (MLP):**  
    *Evaluated to test the potential of deep learning for modeling subtle, non-linear effects.*
  - **CatBoost:**  
    *Specialized in handling categorical variables and showed the best performance in preliminary tests.*

- **Cross-Validation Strategy:**
  - Used 5-fold cross-validation to tune hyperparameters (e.g., `alpha` for Lasso, `max_depth` for Random Forest, `learning_rate` for boosting models).
  - Compared models based on their CV R² scores.

- **Results Overview:**
  - Linear models achieved R² ≈ 0.285.
  - Ensemble methods like Random Forest and XGBoost achieved R² values above 0.47.
  - CatBoost with one-hot encoding produced the highest test R² (≈ 0.4885), making it the final choice.

- **Final Selection:**
  - CatBoost was selected due to its superior performance, robust handling of categorical data, and ease of hyperparameter tuning.

## Model Training and Evaluation

After model selection, I retrained CatBoost on the full training set with extensive hyperparameter tuning:

- **Training Process:**
  - Employed grid search with 5-fold cross-validation to balance model complexity and avoid overfitting.
  - Iteratively adjusted parameters and monitored CV R² to ensure robustness.

- **Hyperparameters:**
  - **depth:** 3  
  - **iterations:** 100  
  - **learning_rate:** 0.1  
  - **loss_function:** RMSE  
  *These settings were chosen because they maximized CV R² while maintaining model efficiency.*

- **Performance Metrics (on a 20\% held-out test set):**
  - **R²:** ≈ 0.4885  
  - **MAE:** ≈ 7.32  
  - **MSE:** ≈ 83.02  
  *These metrics indicate that the model effectively captures the variance in `outcome` and generalizes well.*

- **Interpretation:**
  - The tuning process confirmed that CatBoost’s gradient boosting framework and inherent treatment of categorical variables are particularly effective for this task.

