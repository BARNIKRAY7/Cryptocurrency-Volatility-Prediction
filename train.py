# src/train.py
import yaml
import pandas as pd
from pathlib import Path
from src.data_processing import preprocess_all
from src.features import add_basic_features
from src.model import train_lightgbm

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config('configs/train_config.yaml')
    processed_path = preprocess_all(cfg['data']['raw_dir'], cfg['data']['processed_dir'], cfg['data']['merged_file'])
    df = pd.read_csv(processed_path)
    df_feat = add_basic_features(df, vol_windows=cfg['features']['vol_windows'], target_window=cfg['features']['target_window'])
    feature_cols = [c for c in df_feat.columns if c.startswith('vol_roll_') or c.startswith('ma_') or c in ['liquidity','tr']]
    X = df_feat[feature_cols].fillna(0)
    y = df_feat['target_vol']
    Path(cfg['model']['save_path']).parent.mkdir(parents=True, exist_ok=True)
    train_lightgbm(X, y, cfg, cfg['model']['save_path'])

if __name__ == '__main__':
    main()
