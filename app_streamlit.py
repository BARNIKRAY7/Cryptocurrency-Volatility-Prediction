# src/app_streamlit.py
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
from src.features import add_basic_features

MODEL_PATH = Path('models/lightgbm_vol_model.pkl')
FEATURES_PATH = Path('models/feature_cols.csv')

st.title('Crypto Volatility Predictor')

if not MODEL_PATH.exists():
    st.error('Model not found. Train model using train.py first.')
else:
    model = joblib.load(MODEL_PATH)
    uploaded = st.file_uploader('Upload CSV with OHLCV data')
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write(df.tail())
        df_feat = add_basic_features(df)
        X = df_feat[[c for c in df_feat.columns if c.startswith('vol_roll_') or c.startswith('ma_') or c in ['liquidity','tr']]].fillna(0)
        preds = model.predict(X)
        df_feat['pred_vol'] = preds
        st.write(df_feat[['date','symbol','close','pred_vol']].tail())
