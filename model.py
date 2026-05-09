# src/model.py
import joblib
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def train_lightgbm(X, y, cfg, save_path):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg['training']['test_size'], random_state=cfg['training']['random_state'])
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test)
    params = cfg['model']['params']
    model = lgb.train(params, train_data, valid_sets=[val_data], num_boost_round=cfg['training']['num_boost_round'], early_stopping_rounds=cfg['training']['early_stopping_rounds'])
    preds = model.predict(X_test)
    metrics = {
        'rmse': mean_squared_error(y_test, preds, squared=False),
        'mae': mean_absolute_error(y_test, preds),
        'r2': r2_score(y_test, preds)
    }
    print('Metrics:', metrics)
    joblib.dump(model, save_path)
    print(f'Model saved to {save_path}')
    return model, metrics
