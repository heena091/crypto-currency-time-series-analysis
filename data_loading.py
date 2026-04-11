import pandas as pd
import os

def load_crypto_data(file_path):
    """
    Load cryptocurrency dataset and perform basic preprocessing
    """
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Load dataset
    df = pd.read_csv(file_path)

    # Convert date column to datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')

    # Handle missing values
    df = df.dropna()

    # Reset index
    df.reset_index(drop=True, inplace=True)

    return df


def get_summary_statistics(df):
    """
    Generate basic statistics for the dataset
    """
    return df.describe()


if __name__ == "__main__":
    
    file_path = "data/crypto_prices.csv"

    try:
        data = load_crypto_data(file_path)
        print("Dataset Loaded Successfully")
        print(data.head())

        print("\nSummary Statistics:")
        print(get_summary_statistics(data))

    except Exception as e:
        print(f"Error loading data: {e}")