import sys
import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load CSV data into a pandas DataFrame.
    Parameters:
        file_path (str): Path to the CSV file.
    Returns:
        pd.DataFrame: The loaded dataset.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError as e:
        print(f"Error: The file '{file_path}' was not found.\n{e}")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred while loading '{file_path}': {e}")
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