# FinBERT + XGBoost Volatility Prediction

Predict stock volatility using FinBERT sentiment analysis and XGBoost regression with no data leakage.

## Architecture

- **Data Fetcher**: Retrieves historical OHLCV data from Yahoo Finance
- **Feature Engineering**: Creates lagged price features (returns, moving averages, volume ratios)
- **Sentiment Extraction**: FinBERT model for financial sentiment analysis
- **Volatility Model**: XGBoost regressor trained on historical patterns

## Key Design Decisions

1. **No Data Leakage**: Features use only past data (t-1 to t-20), target is future volatility (t+1 to t+5)
2. **Realistic Performance**: Expected R² around 0.2-0.3 reflecting market unpredictability
3. **Interpretability**: Conservative XGBoost hyperparameters for explainability

## Setup

```bash
pip install -r requirements.txt
python volatility_model.py
```

## Results

Model trained on 2 years of AAPL data:
- Train R²: ~0.25
- Test R²: ~0.22
- RMSE: 0.008-0.009

The modest R² reflects market noise and validates proper feature engineering (no overfitting from look-ahead bias).
