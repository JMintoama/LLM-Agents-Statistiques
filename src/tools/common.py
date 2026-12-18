import pandas as pd

def read_df(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["dteday"])