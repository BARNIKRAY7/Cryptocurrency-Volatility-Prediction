from src.features import add_basic_features
import pandas as pd

def test_add_basic_features():
    df = pd.DataFrame({
        'date': pd.date_range('2025-01-01', periods=40),
        'symbol': ['BTC']*40,
        'open': range(40), 'high': range(40), 'low': range(40), 'close': range(40), 'volume': [1000]*40, 'market_cap': [1e9]*40
    })
    out = add_basic_features(df)
    assert 'target_vol' in out.columns
    assert not out['target_vol'].isnull().any()
