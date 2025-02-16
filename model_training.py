import sys
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Try importing preprocessing functions from data_preprocessing.py
try:
    from data_preprocessing import load_data, preprocess_data, final_split
except ImportError:
    logging.error("Could not import functions from data_preprocessing.py. Make sure it is in the same directory.")
    sys.exit(1)


def train_and_evaluate_model(model, param_grid, X_train, y_train, X_test, y_test, model_name, cv=5):
    """
    Performs hyperparameter tuning with GridSearchCV on the given model,
    refits on the entire training set with the best parameters, predicts on X_test,
    and computes evaluation metrics (R², MAE, MSE).
    Parameters:
        model: The regression model instance.
        param_grid (dict): Hyperparameter grid for tuning.
        X_train, y_train: Training data.
        X_test, y_test: Test data.
        model_name (str): Name of the model (for logging).
        cv (int): Number of cross-validation folds.
    Returns:
        dict: A dictionary with keys 'best_params', 'cv_scores', 'R2', 'MAE', 'MSE'.
    """
    logging.info(f"Starting grid search for {model_name} ...")
    grid = GridSearchCV(model, param_grid, cv=cv, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    logging.info(f"{model_name}: Best parameters: {grid.best_params_}")
    logging.info(f"{model_name}: Best cross-validation R²: {grid.best_score_:.4f}")

    # IMPORTANT: For this step we need to see the output first.
    print(f"*** {model_name} GridSearchCV Completed ***")
    print(f"Best parameters for {model_name}: {grid.best_params_}")
    print(f"Best CV R² for {model_name}: {grid.best_score_:.4f}")
    print("Please check the output above and note the best parameters before proceeding.\n")

    # Refit best model on full training set and predict on test set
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

    # Preprocess the data using the chosen encoding method
    logging.info(f"=== Preprocessing with {encoding_type} encoding ===")
    df_processed = preprocess_data(df_raw.copy(), scale_numeric=True, encoding_type=encoding_type)
    logging.info(f"{encoding_type.capitalize()} encoded dataset shape: {df_processed.shape}")

    # Split into training and test sets
    X_train, X_test, y_train, y_test = final_split(df_processed, target='outcome')
    logging.info(f"Train/Test split: X_train: {X_train.shape}, X_test: {X_test.shape}")

    # Define parameter grids for each model
    param_grids = {
        'Ridge': {'alpha': [0.01, 0.1, 1.0, 10]},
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

    # Initialize models with sensible defaults
    models = {
        'Ridge': Ridge(),
        'RandomForest': RandomForestRegressor(random_state=123),
        'XGBoost': XGBRegressor(random_state=123, objective='reg:squarederror', verbosity=0),
        'MLP': MLPRegressor(max_iter=500, random_state=123)
    }

    results_list = []

    for model_name, model in models.items():
        logging.info(f"--- Training {model_name} with {encoding_type} encoding ---")
        result = train_and_evaluate_model(model, param_grids[model_name],
                                          X_train, y_train, X_test, y_test,
                                          model_name=model_name, cv=5)
        results_list.append(result)

    return results_list


def main():
    # We will run the training for both encoding variants.
    results = {}

    for encoding in ['one-hot', 'ordinal']:
        logging.info(f"##### Starting model training for encoding: {encoding} #####")
        results[encoding] = run_model_training(encoding)

        # For this step we need to see the output first.
        print(f"\n=== Results for {encoding} encoding ===")
        for res in results[encoding]:
            print(res)
        print("\nPlease review the above results for the {0} encoding variant.".format(encoding))
        print("If further adjustments are needed, note them and then continue to the next encoding.\n")

    # Step 6.8: Model Selection & Next Steps
    # Compare the test set performance across models and encodings.
    # (For now, the script prints the results. Please check which model (and encoding) yields the highest R².)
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
    print("\nFor this step we need to see the output first. Please review the comparison table above and then provide:")
    print(" - Which model and encoding variant achieved the highest R² on the test set?")
    print(" - Any additional insights from the MAE/MSE values that might inform further tuning.")
    print(
        "\nOnce you have this information, we can proceed with final model selection and possible ensembling/stacking.")

    logging.info("Model training and evaluation completed.")


if __name__ == '__main__':
    main()