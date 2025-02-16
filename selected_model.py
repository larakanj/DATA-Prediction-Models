import sys
import logging
import pandas as pd
import numpy as np
import joblib
from catboost import CatBoostRegressor  # <-- CatBoost import

# Import preprocessing functions from our training pipeline
try:
    from data_preprocessing import load_data, preprocess_data
except ImportError:
    logging.error("Could not import functions from data_preprocessing.py. Ensure it is in the same directory.")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def retrain_final_model(df_train, encoding_type="one-hot"):
    """
    Retrains the best model (CatBoost) on the full training dataset using the best hyperparameters
    found during grid search.

    Parameters:
        df_train (pd.DataFrame): Full training dataset.
        encoding_type (str): "one-hot" or "ordinal" (here we use "one-hot" since it gave the best performance).

    Returns:
        CatBoostRegressor: The retrained CatBoost model.
        pd.DataFrame: The fully preprocessed training DataFrame.
    """
    # Preprocess training data using the selected encoding variant
    df_processed = preprocess_data(df_train.copy(), scale_numeric=True, encoding_type=encoding_type)

    # Separate features and target
    X = df_processed.drop(columns=['outcome'])
    y = df_processed['outcome']

    # Initialize and train the CatBoost model with best hyperparameters from your grid search
    model = CatBoostRegressor(
        depth=3,
        iterations=100,
        learning_rate=0.1,
        loss_function='RMSE',
        random_state=123,
        verbose=0
    )
    model.fit(X, y)

    logging.info("Final CatBoost model retrained on the full training set.")
    return model, df_processed


def preprocess_test_set(df_test, encoding_type="one-hot"):
    """
    Applies the same preprocessing pipeline to the test dataset.

    Parameters:
        df_test (pd.DataFrame): Raw test dataset.
        encoding_type (str): "one-hot" or "ordinal" (use the same as training).

    Returns:
        pd.DataFrame: Preprocessed test set ready for prediction.
    """
    # The test set undergoes the same preprocessing steps as the training set.
    df_processed = preprocess_data(df_test.copy(), scale_numeric=True, encoding_type=encoding_type)

    # Since the test set does not have the target, drop 'outcome' if present.
    if 'outcome' in df_processed.columns:
        df_processed = df_processed.drop(columns=['outcome'])

    return df_processed


def main():
    # Load full training data
    df_train = load_data('CW1_train.csv')

    # Retrain final CatBoost model on full training data (using one-hot encoding)
    final_model, _ = retrain_final_model(df_train, encoding_type="one-hot")

    # Load held-out test data (assumed to be provided as 'CW1_test.csv' in the evaluation environment)
    try:
        df_test = pd.read_csv('CW1_test.csv')
        logging.info(f"Test data loaded successfully. Shape: {df_test.shape}")
    except Exception as e:
        logging.error(f"Error loading test data: {e}")
        sys.exit(1)

    # Preprocess the test set using the same pipeline
    X_test = preprocess_test_set(df_test, encoding_type="one-hot")

    # Generate predictions on the test set
    yhat = final_model.predict(X_test)

    # Create submission DataFrame (single column "yhat")
    submission = pd.DataFrame({'yhat': yhat})

    # Save the submission to CSV
    submission.to_csv('CW1_submission.csv', index=False)
    logging.info("Final submission saved as 'CW1_submission.csv'.")


if __name__ == '__main__':
    main()