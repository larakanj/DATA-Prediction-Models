import sys
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import joblib  # For storing the scaler

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load CSV data into a pandas DataFrame.

    Parameters:
      file_path (str): Path to the CSV file.

    Returns:
      pd.DataFrame: Loaded DataFrame.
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
    Merge rare categories in the specified categorical columns into a single category 'Other'
    if their count is below the threshold.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      cat_columns (list): List of categorical column names.
      threshold (int): Minimum count required to keep a category.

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


def winsorize_column(df: pd.DataFrame, col: str, percentile: float = 0.995) -> pd.DataFrame:
    """
    Winsorize (cap) extreme values in a column at the specified upper percentile.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      col (str): Column name.
      percentile (float): Upper percentile at which to cap values.

    Returns:
      pd.DataFrame: DataFrame with the specified column winsorized.
    """
    if col not in df.columns:
        logging.warning(f"Column '{col}' not found for winsorization.")
        return df
    upper_bound = df[col].quantile(percentile)
    before = df[col].max()
    df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
    after = df[col].max()
    logging.info(f"Winsorized column '{col}': cap at {upper_bound:.2f} (max before: {before:.2f}, after: {after:.2f})")
    return df


def ordinal_encode(df: pd.DataFrame, col: str, mapping: dict) -> pd.DataFrame:
    """
    Ordinally encode a categorical column using the provided mapping.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      col (str): Column name.
      mapping (dict): Mapping of original categories to ordinal integers.

    Returns:
      pd.DataFrame: DataFrame with the column ordinally encoded.
    """
    if col in df.columns:
        df[col] = df[col].map(mapping)
        logging.info(f"Applied ordinal encoding to '{col}' using mapping: {mapping}")
    else:
        logging.warning(f"Column '{col}' not found for ordinal encoding.")
    return df


def scale_features_inplace(df: pd.DataFrame, continuous_cols: list) -> StandardScaler:
    """
    Scale continuous numeric features using StandardScaler. The DataFrame is updated in-place.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      continuous_cols (list): List of continuous column names to scale.

    Returns:
      StandardScaler: The fitted scaler.
    """
    scaler = StandardScaler()
    df[continuous_cols] = scaler.fit_transform(df[continuous_cols])
    logging.info(f"Scaled continuous numeric features: {continuous_cols}")
    return scaler


def preprocess_data(df: pd.DataFrame, scale_numeric: bool = True, encoding_type: str = "one-hot",
                    skip_merge: bool = False) -> pd.DataFrame:
    """
    Preprocess the dataset through multiple steps:
      1. Filter out rows with physically impossible or nonsensical values.
      2. (Optional) Merge rare categories (unless skip_merge is True).
      3. Winsorize extreme values for key numeric columns.
      4. Log-transform 'price' and 'carat' (creating 'price_log' and 'carat_log').
      5. Create new features: 'volume', 'carat_depth', 'carat_log_volume'.
      6. Encode categorical variables using either one-hot or ordinal encoding.
      7. Optionally scale continuous numeric features.

    Parameters:
      df (pd.DataFrame): Raw dataset.
      scale_numeric (bool): Whether to scale continuous numeric features.
      encoding_type (str): Encoding method ('one-hot' or 'ordinal').
      skip_merge (bool): If True, skip the internal merging of rare categories.

    Returns:
      pd.DataFrame: The preprocessed DataFrame.
    """
    # 1. Filter out rows with invalid values.
    initial_shape = df.shape
    df = df[
        (df['x'] > 0) & (df['x'] < 15) &
        (df['y'] > 0) & (df['y'] < 15) &
        (df['z'] > 0) & (df['z'] < 15) &
        (df['depth'] > 0) &
        (df['table'] > 0) &
        (df['price'] > 0)
        ]
    logging.info(f"Filtered rows with nonsensical values. Shape went from {initial_shape} to {df.shape}")

    # 2. (Optional) Merge rare categories if skip_merge is False.
    if not skip_merge:
        categorical_cols = ['cut', 'color', 'clarity']
        df = merge_rare_categories(df, categorical_cols, threshold=50)
    else:
        logging.info("skip_merge=True: Skipping merging of rare categories.")

    # 3. Winsorize extreme values for key numeric columns.
    columns_to_winsorize = [
        'price', 'carat', 'x', 'y', 'z', 'depth', 'table',
        'a1', 'a2', 'a3', 'a4', 'a5', 'b1', 'b2', 'b3', 'b4', 'b5',
        'a6', 'a7', 'a8', 'a9', 'a10', 'b6', 'b7', 'b8', 'b9', 'b10'
    ]
    for col in columns_to_winsorize:
        if col in df.columns:
            df = winsorize_column(df, col, percentile=0.995)

    # 4. Log-transform 'price' and 'carat'
    df['price_log'] = np.log(df['price'])
    logging.info("Applied log transformation to 'price' to create 'price_log'.")
    df['carat_log'] = np.log(df['carat'])
    logging.info("Applied log transformation to 'carat' to create 'carat_log'.")

    # 5. Create new features: 'volume', 'carat_depth', 'carat_log_volume'
    df['volume'] = df['x'] * df['y'] * df['z']
    logging.info("Created 'volume' feature as x * y * z.")
    df['carat_depth'] = df['carat'] * df['depth']
    logging.info("Created interaction feature 'carat_depth' = carat * depth.")
    df['carat_log_volume'] = df['carat_log'] * df['volume']
    logging.info("Created interaction feature 'carat_log_volume' = carat_log * volume.")

    # 6. Encode categorical variables
    categorical_cols = ['cut', 'color', 'clarity']
    if encoding_type.lower() == "ordinal":
        # Define ordinal mappings.
        cut_mapping = {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5}
        color_mapping = {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7}
        clarity_mapping = {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5, 'VVS2': 6, 'VVS1': 7, 'IF': 8}
        df = ordinal_encode(df, 'cut', cut_mapping)
        df = ordinal_encode(df, 'color', color_mapping)
        df = ordinal_encode(df, 'clarity', clarity_mapping)
    elif encoding_type.lower() == "one-hot":
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
        logging.info("Applied one-hot encoding to categorical variables without dropping any category.")
    else:
        logging.error(f"Invalid encoding_type '{encoding_type}'. Use 'one-hot' or 'ordinal'.")
        sys.exit(1)

    # 7. Optionally scale continuous numeric features
    if scale_numeric:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'outcome' in numeric_cols:
            numeric_cols.remove('outcome')
        # Exclude binary columns (one-hot encoded) by checking for exactly 2 unique values.
        continuous_cols = [col for col in numeric_cols if df[col].nunique() > 2]
        scaler = scale_features_inplace(df, continuous_cols)
        joblib.dump(scaler, f'scaler_{encoding_type.lower()}.joblib')
        logging.info(f"Stored the fitted scaler as 'scaler_{encoding_type.lower()}.joblib'.")

    return df


def final_split(df: pd.DataFrame, target: str = 'outcome', test_size: float = 0.2, random_state: int = 123) -> tuple:
    """
    Split the preprocessed dataset into training and validation sets.

    Parameters:
      df (pd.DataFrame): The preprocessed DataFrame.
      target (str): The name of the target column.
      test_size (float): Proportion of the dataset to include in the test split.
      random_state (int): Random state for reproducibility.

    Returns:
      tuple: (X_train, X_test, y_train, y_test)
    """
    if target not in df.columns:
        logging.error(f"Target column '{target}' not found in the DataFrame.")
        sys.exit(1)
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logging.info(f"Performed train-test split: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def evaluate_model(X, y, cv: int = 5) -> float:
    """
    Train a Linear Regression model using cross-validation and return the average R² score.

    Parameters:
      X (pd.DataFrame): Features.
      y (pd.Series): Target variable.
      cv (int): Number of cross-validation folds.

    Returns:
      float: Average R² score across folds.
    """
    model = LinearRegression()
    scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
    avg_score = np.mean(scores)
    logging.info(f"Cross-validation R² scores: {scores}, Average R²: {avg_score:.4f}")
    return avg_score


def main():
    # Define CSV file path
    csv_file = 'CW1_train.csv'

    # Load the dataset
    df = load_data(csv_file)

    # --- Variant 1: One-Hot Encoding ---
    logging.info("=== Preprocessing with One-Hot Encoding ===")
    df_onehot = preprocess_data(df.copy(), scale_numeric=True, encoding_type="one-hot")
    logging.info(f"One-hot encoded dataset shape: {df_onehot.shape}")

    X_onehot, X_test_onehot, y_onehot, y_test_onehot = final_split(df_onehot, target='outcome')
    onehot_score = evaluate_model(X_onehot, y_onehot, cv=5)
    print(f"One-Hot Encoding: Average CV R² = {onehot_score:.4f}")

    # --- Variant 2: Ordinal Encoding ---
    logging.info("=== Preprocessing with Ordinal Encoding ===")
    df_ordinal = preprocess_data(df.copy(), scale_numeric=True, encoding_type="ordinal")
    logging.info(f"Ordinal encoded dataset shape: {df_ordinal.shape}")

    X_ordinal, X_test_ordinal, y_ordinal, y_test_ordinal = final_split(df_ordinal, target='outcome')
    ordinal_score = evaluate_model(X_ordinal, y_ordinal, cv=5)
    print(f"Ordinal Encoding: Average CV R² = {ordinal_score:.4f}")

    # Compare performance and print the best encoding method
    if onehot_score > ordinal_score:
        logging.info("One-hot encoding yields better performance based on CV R².")
        print("Recommended encoding: One-hot encoding.")
    elif ordinal_score > onehot_score:
        logging.info("Ordinal encoding yields better performance based on CV R².")
        print("Recommended encoding: Ordinal encoding.")
    else:
        logging.info("Both encoding methods yield similar performance.")
        print("Recommended encoding: One-hot encoding (default).")

    logging.info("Data preprocessing, model training, and evaluation completed.")


if __name__ == '__main__':
    main()