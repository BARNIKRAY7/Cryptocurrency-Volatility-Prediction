# src/features.py
import pandas as pd

def add_basic_features(df: pd.DataFrame, vol_windows=(7,14,30), target_window=7) -> pd.DataFrame:
    df = df.sort_values(['symbol','date']).copy()
    df['ret'] = df.groupby('symbol')['close'].pct_change()
    df['tr'] = (df[['high','low','close']].max(axis=1) - df[['high','low','close']].min(axis=1)).abs()
    for w in vol_windows:
        df[f'vol_roll_{w}'] = df.groupby('symbol')['ret'].rolling(w).std().reset_index(0,drop=True)
        df[f'ma_{w}'] = df.groupby('symbol')['close'].rolling(w).mean().reset_index(0,drop=True)
    df['liquidity'] = df['volume'] / (df['market_cap'] + 1e-9)
    df['target_vol'] = df.groupby('symbol')['ret'].apply(lambda s: s.shift(-1).rolling(target_window).std()).reset_index(0,drop=True)
    df = df.dropna().reset_index(drop=True)
    return df
