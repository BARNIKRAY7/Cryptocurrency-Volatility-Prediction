# src/data_processing.py
import pandas as pd
from pathlib import Path

def load_and_standardize(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    mapping = {"marketcap": "market_cap", "market_cap_usd": "market_cap"}
    df = df.rename(columns=mapping)
    df['date'] = pd.to_datetime(df['date'])
    return df

def preprocess_all(raw_dir: str, processed_dir: str, merged_name: str = 'merged_processed.csv'):
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    all_dfs = []
    for f in raw_dir.glob('*.csv'):
        df = load_and_standardize(f)
        df = df.sort_values(['symbol','date'])
        df = df.groupby('symbol', group_keys=False).apply(lambda g: g.ffill().bfill())
        all_dfs.append(df)
    merged = pd.concat(all_dfs, ignore_index=True)
    out_path = Path(processed_dir) / merged_name
    merged.to_csv(out_path, index=False)
    print(f'Wrote processed merged file to {out_path}')
    return out_path

if __name__ == '__main__':
    preprocess_all('data/raw', 'data/processed')
