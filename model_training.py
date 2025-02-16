import sys
import logging
import pandas as pd
import numpy as np

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Import linear models and others
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
import joblib

# Try to import LightGBM and CatBoost
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    logging.warning("LightGBM is not installed; skipping its evaluation.")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    logging.warning("CatBoost is not installed; skipping its evaluation.")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Import preprocessing functions
try:
    from data_preprocessing import load_data, preprocess_data, final_split
except ImportError:
    logging.error("Could not import functions from data_preprocessing.py. Make sure it is in the same directory.")
    sys.exit(1)


def train_and_evaluate_model(model, param_grid, X_train, y_train, X_test, y_test, model_name, cv=5):
    """
    Performs hyperparameter tuning with GridSearchCV on the given model,
    refits on the full training set with the best parameters, predicts on X_test,
    and computes evaluation metrics (R², MAE, MSE).

    Parameters:
        model: Regression model instance.
        param_grid (dict): Hyperparameter grid for tuning.
        X_train, y_train: Training data.
        X_test, y_test: Test data.
        model_name (str): Name of the model (for logging).
        cv (int): Number of cross-validation folds.

    Returns:
        dict: Results dictionary containing best parameters, CV score, and test metrics.
    """
    logging.info(f"Starting grid search for {model_name} ...")
    grid = GridSearchCV(model, param_grid, cv=cv, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    logging.info(f"{model_name}: Best parameters: {grid.best_params_}")
    logging.info(f"{model_name}: Best CV R²: {grid.best_score_:.4f}")

    # Print results for manual inspection
    print(f"*** {model_name} GridSearchCV Completed ***")
    print(f"Best parameters for {model_name}: {grid.best_params_}")
    print(f"Best CV R² for {model_name}: {grid.best_score_:.4f}\n")

    # Refit on the full training set and predict on the test set
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    results = {
        'model': model_name,
        'best_params': grid.best_params_,
        'cv_best_score': grid.best_score_,
        'test_R2': r2,
        'test_MAE': mae,
        'test_MSE': mse
    }
    logging.info(f"{model_name}: Test set R²: {r2:.4f}, MAE: {mae:.4f}, MSE: {mse:.4f}")
    return results


def run_model_training(encoding_type):
    """
    Loads raw data, preprocesses it using the specified encoding type,
    splits the data, and then trains and evaluates all models.

    Parameters:
        encoding_type (str): Either "one-hot" or "ordinal".

    Returns:
        List of results dictionaries for each model.
    """
    # Load raw data
    df_raw = load_data('CW1_train.csv')

    # Preprocess data with the selected encoding
    logging.info(f"=== Preprocessing with {encoding_type} encoding ===")
    df_processed = preprocess_data(df_raw.copy(), scale_numeric=True, encoding_type=encoding_type)
    logging.info(f"{encoding_type.capitalize()} encoded dataset shape: {df_processed.shape}")

    # Split into training and test sets
    X_train, X_test, y_train, y_test = final_split(df_processed, target='outcome')
    logging.info(f"Train/Test split: X_train: {X_train.shape}, X_test: {X_test.shape}")

    # Define parameter grids for each model
    param_grids = {
        'Ridge': {'alpha': [0.01, 0.1, 1.0, 10]},
        'Lasso': {'alpha': [0.001, 0.01, 0.1, 1.0]},
        'ElasticNet': {'alpha': [0.001, 0.01, 0.1, 1.0], 'l1_ratio': [0.1, 0.5, 0.9]},
        'SVR': {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'], 'kernel': ['rbf']},
        'RandomForest': {
            'n_estimators': [100, 300],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5]
        },
        'XGBoost': {
            'n_estimators': [100, 300],
            'max_depth': [3, 6],
            'learning_rate': [0.01, 0.1]
        },
        'MLP': {
            'hidden_layer_sizes': [(50,), (100, 50)],
            'alpha': [0.0001, 0.001],
            'learning_rate_init': [0.001, 0.01]
        }
    }

    # Add LightGBM parameter grid if available
    if LIGHTGBM_AVAILABLE:
        param_grids['LightGBM'] = {
            'num_leaves': [31, 63],
            'n_estimators': [100, 300],
            'learning_rate': [0.01, 0.1]
        }

    # Add CatBoost parameter grid if available
    if CATBOOST_AVAILABLE:
        param_grids['CatBoost'] = {
            'iterations': [100, 300],
            'depth': [3, 6],
            'learning_rate': [0.01, 0.1],
            'loss_function': ['RMSE']
        }

    # Initialize model instances with default parameters
    models = {
        'Ridge': Ridge(),
        'Lasso': Lasso(),
        'ElasticNet': ElasticNet(),
        'SVR': SVR(),
        'RandomForest': RandomForestRegressor(random_state=123),
        'XGBoost': XGBRegressor(random_state=123, objective='reg:squarederror', verbosity=0),
        'MLP': MLPRegressor(max_iter=500, random_state=123)
    }

    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMRegressor(random_state=123)
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = CatBoostRegressor(random_state=123, verbose=0)

    results_list = []

    for model_name, model in models.items():
        logging.info(f"--- Training {model_name} with {encoding_type} encoding ---")
        result = train_and_evaluate_model(model, param_grids[model_name],
                                          X_train, y_train, X_test, y_test,
                                          model_name=model_name, cv=5)
        results_list.append(result)

    return results_list


def main():
    # Run training for both encoding variants
    results = {}

    for encoding in ['one-hot', 'ordinal']:
        logging.info(f"##### Starting model training for encoding: {encoding} #####")
        results[encoding] = run_model_training(encoding)

        print(f"\n=== Results for {encoding} encoding ===")
        for res in results[encoding]:
            print(res)
        print(f"\nPlease review the above results for the {encoding} encoding variant.\n")

    # Final comparison across all models and encodings
    print("##### Final Model Comparison #####")
    comparison = []
    for encoding, res_list in results.items():
        for res in res_list:
            comparison.append({
                'encoding': encoding,
                'model': res['model'],
                'test_R2': res['test_R2'],
                'test_MAE': res['test_MAE'],
                'test_MSE': res['test_MSE']
            })
    df_comparison = pd.DataFrame(comparison)
    print(df_comparison)
    print("\nReview the comparison above and decide which model and encoding variant achieved the highest R².\n")

    logging.info("Model training and evaluation completed.")


if __name__ == '__main__':
    main()