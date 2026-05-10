import pandas as pd

def load_and_preprocess(path):

    # Read Excel file properly
    df = pd.read_excel(path, engine="openpyxl")

    # Clean column names
    df.columns = df.columns.str.strip().str.lower()

    # Convert date column
    df['date'] = pd.to_datetime(df['date'])

    # Sort values
    df = df.sort_values(['state', 'date'])

    # Fill missing sales values
    df['sales'] = df['sales'].ffill()

    return df


def create_features(df):

    df['lag_1'] = df['sales'].shift(1)
    df['lag_2'] = df['sales'].shift(2)
    df['lag_3'] = df['sales'].shift(3)

    # Rolling statistics
    df['rolling_mean'] = df['sales'].rolling(3).mean()
    df['rolling_std'] = df['sales'].rolling(3).std()
    # Date features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month

    # Remove null rows
    df = df.dropna()

    return df