import sys
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load CSV data into a pandas DataFrame.
    Parameters:
        file_path (str): Path to the CSV file.
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    try:
        df = pd.read_csv(file_path)
        logging.info(f"Data loaded successfully from {file_path}. Shape: {df.shape}")
        return df
    except Exception as e:
        logging.error(f"Error loading data from {file_path}: {e}")
        sys.exit(1)

def merge_rare_categories(df: pd.DataFrame, cat_columns: list, threshold: int = 50) -> pd.DataFrame:
    """
    Merge rare categories in categorical columns into a single category 'Other' if their count is below the threshold.
    Parameters:
        df (pd.DataFrame): Input DataFrame.
        cat_columns (list): List of categorical column names.
        threshold (int): Minimum count required; categories with counts below threshold will be merged.
    Returns:
        pd.DataFrame: DataFrame with rare categories merged.
    """
    for col in cat_columns:
        if col in df.columns:
            counts = df[col].value_counts()
            rare_categories = counts[counts < threshold].index.tolist()
            if rare_categories:
                logging.info(f"Column '{col}': Merging rare categories {rare_categories} into 'Other'.")
                df[col] = df[col].apply(lambda x: 'Other' if x in rare_categories else x)
            else:
                logging.info(f"Column '{col}': All categories have sufficient counts.")
        else:
            logging.warning(f"Expected categorical column '{col}' not found.")
    return df


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, columns_to_scale: list) -> tuple:
    """
    Scale continuous numeric features using StandardScaler.
    The scaler is fit on the training data and applied to both training and test data.
    Parameters:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Test features.
        columns_to_scale (list): List of column names to scale.
    Returns:
        tuple: Scaled X_train and X_test DataFrames.
    """
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[columns_to_scale] = scaler.fit_transform(X_train[columns_to_scale])
    X_test_scaled[columns_to_scale] = scaler.transform(X_test[columns_to_scale])
    return X_train_scaled, X_test_scaled













def main():
    # define the path and load the data
    csv_file = 'CW1_train.csv'
    df = load_data(csv_file)

    # Print basic information about the DataFrame
    print("=== DataFrame Shape ===")
    print(df.shape)

    print("\n=== First 5 Rows (Head) ===")
    print(df.head())

    print("\n=== DataFrame Info ===")
    df.info()


if __name__ == '__main__':
    main()