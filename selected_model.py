import sys
import logging
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor

# We rely on your data_preprocessing.py for loading and preprocessing.
# Make sure that data_preprocessing.preprocess_data supports a skip_merge parameter.
try:
    from data_preprocessing import load_data, preprocess_data
except ImportError:
    logging.error("Could not import from data_preprocessing.py. Ensure it is in the same directory.")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def find_rare_categories(df: pd.DataFrame, cat_columns: list, threshold: int = 50) -> dict:
    """
    For each column in cat_columns, find categories with counts below the threshold.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      cat_columns (list): List of categorical column names.
      threshold (int): Minimum count for a category to be kept.

    Returns:
      dict: A dictionary mapping each column to a set of rare categories.
    """
    merges_map = {}
    for col in cat_columns:
        if col not in df.columns:
            logging.warning(f"[find_rare_categories] Column '{col}' not found in df.")
            merges_map[col] = set()
            continue

        value_counts = df[col].value_counts()
        rare = value_counts[value_counts < threshold].index
        merges_map[col] = set(rare)
        logging.info(
            f"[find_rare_categories] Column '{col}': found {len(rare)} categories below threshold={threshold}.")
    return merges_map


def apply_rare_categories(df: pd.DataFrame, merges_map: dict) -> pd.DataFrame:
    """
    Replace the rare categories (as defined in merges_map) with 'Other'.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      merges_map (dict): Dictionary mapping column names to sets of rare categories.

    Returns:
      pd.DataFrame: The DataFrame with rare categories merged.
    """
    for col, rare_cats in merges_map.items():
        if col not in df.columns:
            continue
        if not rare_cats:
            continue
        df[col] = df[col].apply(lambda x: "Other" if x in rare_cats else x)
        logging.info(f"[apply_rare_categories] Merged {len(rare_cats)} rare categories in '{col}' into 'Other'.")
    return df


def retrain_final_model(df_train: pd.DataFrame, cat_columns: list, encoding_type: str = "one-hot",
                        threshold: int = 50) -> tuple:
    """
    Preprocesses the training data, applies rare category merging, and retrains the final CatBoost model.

    Parameters:
      df_train (pd.DataFrame): The full training dataset.
      cat_columns (list): List of categorical columns.
      encoding_type (str): Encoding method ('one-hot' or 'ordinal').
      threshold (int): Threshold for merging rare categories.

    Returns:
      tuple: (final_model, merges_map, train_columns)
        - final_model: The trained CatBoostRegressor.
        - merges_map: The mapping of rare categories used.
        - train_columns: The final set of feature columns used in training.
    """
    # Identify and merge rare categories in the training set.
    merges_map = find_rare_categories(df_train, cat_columns, threshold=threshold)
    df_train_merged = apply_rare_categories(df_train.copy(), merges_map)

    # Preprocess training data using the updated function.
    logging.info("[retrain_final_model] Preprocessing training data with skip_merge=True.")
    df_proc_train = preprocess_data(
        df_train_merged,
        scale_numeric=True,
        encoding_type=encoding_type,
        skip_merge=True  # Skip internal merging as we've done it here.
    )

    # Separate features and target.
    X_train = df_proc_train.drop(columns=["outcome"])
    y_train = df_proc_train["outcome"]

    # Save the final training feature columns for consistent test processing.
    train_columns = X_train.columns

    # Train the final CatBoost model.
    model = CatBoostRegressor(
        depth=3,
        iterations=100,
        learning_rate=0.1,
        loss_function='RMSE',
        random_state=123,
        verbose=0
    )
    model.fit(X_train, y_train)
    logging.info("Final CatBoost model retrained on the entire training set.")

    return model, merges_map, train_columns


def preprocess_test_set(df_test: pd.DataFrame, merges_map: dict, train_columns,
                        encoding_type: str = "one-hot") -> pd.DataFrame:
    """
    Applies the same rare category merges and preprocessing steps to the test set,
    then reindexes the DataFrame to match the training set.

    Parameters:
      df_test (pd.DataFrame): The raw test dataset.
      merges_map (dict): The mapping of rare categories from training.
      train_columns: The set of feature columns from training.
      encoding_type (str): Encoding method ('one-hot' or 'ordinal').

    Returns:
      pd.DataFrame: The preprocessed test DataFrame with columns ordered to match training.
    """
    # Apply rare category merging.
    df_test_merged = apply_rare_categories(df_test.copy(), merges_map)

    # Preprocess the test data with skip_merge=True.
    logging.info("[preprocess_test_set] Preprocessing test data with skip_merge=True.")
    df_proc_test = preprocess_data(
        df_test_merged,
        scale_numeric=True,
        encoding_type=encoding_type,
        skip_merge=True
    )

    # Remove 'outcome' if it exists.
    if "outcome" in df_proc_test.columns:
        df_proc_test.drop(columns=["outcome"], inplace=True, errors="ignore")

    # Reindex the columns to match the training set.
    missing_cols = [col for col in train_columns if col not in df_proc_test.columns]
    extra_cols = [col for col in df_proc_test.columns if col not in train_columns]
    if missing_cols:
        logging.info(f"[preprocess_test_set] Missing {len(missing_cols)} columns in test data; filling with 0.")
        for col in missing_cols:
            df_proc_test[col] = 0.0
    if extra_cols:
        logging.info(f"[preprocess_test_set] Dropping {len(extra_cols)} extra columns from test data.")
        df_proc_test.drop(columns=extra_cols, inplace=True, errors="ignore")

    df_proc_test = df_proc_test[train_columns]
    return df_proc_test


def main():
    # Load the full training data.
    df_train = load_data("CW1_train.csv")

    # Define the categorical columns.
    cat_columns = ["cut", "color", "clarity"]

    # Retrain the final CatBoost model using one-hot encoding.
    final_model, merges_map, train_columns = retrain_final_model(
        df_train=df_train,
        cat_columns=cat_columns,
        encoding_type="one-hot",
        threshold=50
    )

    # Load the test data.
    try:
        df_test = pd.read_csv("CW1_test.csv")
        logging.info(f"Test data loaded successfully. Shape: {df_test.shape}")
    except Exception as e:
        logging.error(f"Error loading test data: {e}")
        sys.exit(1)

    # Preprocess the test set using the same merges and column ordering.
    X_test = preprocess_test_set(
        df_test=df_test,
        merges_map=merges_map,
        train_columns=train_columns,
        encoding_type="one-hot"
    )

    # Generate predictions on the test set.
    yhat = final_model.predict(X_test)

    # Create the submission DataFrame and save to CSV.
    submission = pd.DataFrame({"yhat": yhat})
    submission.to_csv("CW1_submission_k23085345.csv", index=False)
    logging.info("Final submission saved as 'CW1_submission_k23085345.csv'.")


if __name__ == "__main__":
    main()