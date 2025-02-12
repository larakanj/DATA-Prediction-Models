import sys
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib  # For storing the scaler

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


def scale_features_inplace(df: pd.DataFrame, continuous_cols: list) -> StandardScaler:
    """
    Scale continuous numeric features using StandardScaler, update the DataFrame inplace,
    and return the fitted scaler for later use.
    Parameters:
        df (pd.DataFrame): DataFrame containing the features.
        continuous_cols (list): List of column names to scale.
    Returns:
        StandardScaler: The fitted scaler object.
    """
    scaler = StandardScaler()
    df[continuous_cols] = scaler.fit_transform(df[continuous_cols])
    logging.info(f"Scaled continuous numeric features: {continuous_cols}")
    return scaler


def preprocess_data(df: pd.DataFrame, scale_numeric: bool = True) -> pd.DataFrame:
    """
    Preprocess the dataset:
      - Remove rows with physically impossible dimensions (x, y, z >= 15 mm)
      - Remove rows with zero or negative 'price'
      - Log-transform 'price' (creating 'price_log')
      - Create a new 'volume' feature (x * y * z)
      - Merge rare categories in 'cut', 'color', and 'clarity'
      - One-hot encode categorical variables without dropping any category
      - Optionally scale continuous numeric features and store the scaler
    Parameters:
        df (pd.DataFrame): Raw dataset.
        scale_numeric (bool): Whether to scale continuous numeric features.
    Returns:
        pd.DataFrame: Preprocessed dataset.
    """
    # 1. Remove physically impossible outliers: x, y, z must be less than 15 mm
    initial_shape = df.shape
    df = df[(df['x'] < 15) & (df['y'] < 15) & (df['z'] < 15)]
    logging.info(f"Removed physically impossible outliers. Shape went from {initial_shape} to {df.shape}")

    # 2. Remove rows with zero or negative price, since log transformation is undefined there
    initial_shape = df.shape
    df = df[df['price'] > 0]
    logging.info(f"Removed rows with non-positive price values. Shape went from {initial_shape} to {df.shape}")

    # 3. Log-transform 'price' to create 'price_log'
    df['price_log'] = np.log(df['price'])
    logging.info("Applied log transformation to 'price' to create 'price_log'.")

    # 4. Create 'volume' feature from x, y, and z
    df['volume'] = df['x'] * df['y'] * df['z']
    logging.info("Created 'volume' feature as x * y * z.")

    # 5. Check and merge rare categories in the specified categorical columns
    categorical_cols = ['cut', 'color', 'clarity']
    df = merge_rare_categories(df, categorical_cols, threshold=50)

    # 6. One-hot encode categorical variables
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
    logging.info("Applied one-hot encoding to categorical variables without dropping any category.")

    # 7. Optionally scale continuous numeric features
    if scale_numeric:
        # Identify all numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Exclude the target 'outcome'
        if 'outcome' in numeric_cols:
            numeric_cols.remove('outcome')
        # Exclude binary columns (one-hot encoded) by checking for exactly 2 unique values
        continuous_cols = [col for col in numeric_cols if df[col].nunique() > 2]
        scaler = scale_features_inplace(df, continuous_cols)
        # Store the fitted scaler to disk for future use (e.g., on a separate test set)
        joblib.dump(scaler, 'scaler.joblib')
        logging.info("Stored the fitted scaler as 'scaler.joblib'.")

    return df


def final_split(df: pd.DataFrame, target: str = 'outcome', test_size: float = 0.2, random_state: int = 123) -> tuple:
    """
    Split the preprocessed dataset into training and validation sets.
    Parameters:
        df (pd.DataFrame): Preprocessed dataset.
        target (str): Name of the target column.
        test_size (float): Fraction of data to be used for validation.
        random_state (int): Random seed for reproducibility.
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    if target not in df.columns:
        logging.error(f"Target column '{target}' not found in the DataFrame.")
        sys.exit(1)
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    logging.info(f"Performed train-test split: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def main():
    csv_file = 'CW1_train.csv'
    df = load_data(csv_file)

    # Preprocess the dataset (cleaning, feature engineering, and encoding)
    df_processed = preprocess_data(df, scale_numeric=True)

    # Final check: Print processed dataset shape and preview
    logging.info(f"Processed dataset shape: {df_processed.shape}")
    print("Processed dataset preview:")
    print(df_processed.head())

    # Split the dataset into training and validation sets
    X_train, X_test, y_train, y_test = final_split(df_processed, target='outcome')
    logging.info(f"Final split: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

    logging.info("Data preprocessing and splitting completed.")


if __name__ == '__main__':
    main()