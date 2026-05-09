# Crypto Volatility Prediction

Predict short-term realized volatility for cryptocurrencies using historical OHLCV & market cap data.

## Quickstart

1. Create virtualenv and install requirements:

```bash
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Place CSV files in `data/raw/`.

3. Train model:

```bash
python src/train.py --config configs/train_config.yaml
```

4. Run Streamlit app:

```bash
streamlit run src/app_streamlit.py
```