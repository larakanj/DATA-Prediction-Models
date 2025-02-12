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