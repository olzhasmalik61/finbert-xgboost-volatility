import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def fetch_data(ticker="AAPL", start_date=None, end_date=None, period="1y"):
    """
    Fetch historical stock data from Yahoo Finance.
    
    Args:
        ticker: Stock ticker symbol
        start_date: Start date for historical data (YYYY-MM-DD format)
        end_date: End date for historical data (YYYY-MM-DD format)
        period: Period for data if dates not specified (1y, 5y, max, etc.)
    
    Returns:
        DataFrame with OHLCV data
    """
    if start_date is None and end_date is None:
        data = yf.download(ticker, period=period, progress=False)
    else:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    
    return data


def calculate_volatility(data, window=5):
    """
    Calculate historical volatility as the rolling standard deviation of returns.
    
    Args:
        data: DataFrame with adjusted close prices
        window: Rolling window size in days
    
    Returns:
        Series with volatility values
    """
    returns = data['Adj Close'].pct_change()
    volatility = returns.rolling(window=window).std()
    return volatility


def prepare_price_features(data, lookback=20):
    """
    Create price-based features from historical OHLCV data.
    Use only past data (no look-ahead bias).
    
    Args:
        data: DataFrame with OHLCV data
        lookback: Number of past days to use for features
    
    Returns:
        DataFrame with engineered features
    """
    df = data.copy()
    
    # Past returns (up to 1 day ago, no future data)
    df['return_1d_past'] = df['Adj Close'].shift(1).pct_change()
    df['return_5d_past'] = df['Adj Close'].shift(1).pct_change(periods=5)
    
    # Past volatility
    df['vol_5d_past'] = df['Adj Close'].shift(1).pct_change().rolling(5).std()
    df['vol_20d_past'] = df['Adj Close'].shift(1).pct_change().rolling(20).std()
    
    # Price momentum (past only)
    df['sma_5'] = df['Adj Close'].shift(1).rolling(5).mean()
    df['sma_20'] = df['Adj Close'].shift(1).rolling(20).mean()
    df['price_to_sma5'] = df['Adj Close'] / df['sma_5']
    df['price_to_sma20'] = df['Adj Close'] / df['sma_20']
    
    # Volume features
    df['volume_sma'] = df['Volume'].shift(1).rolling(5).mean()
    df['volume_ratio'] = df['Volume'] / (df['volume_sma'] + 1)
    
    return df


def create_dataset(data, target_window=5):
    """
    Create ML dataset with proper target alignment (no data leakage).
    Target is future volatility, features use only past data.
    
    Args:
        data: DataFrame with OHLCV data
        target_window: Window for future volatility (e.g., 5 days ahead)
    
    Returns:
        Tuple of (features_df, target_series)
    """
    features = prepare_price_features(data, lookback=20)
    
    # Target: volatility of the NEXT 'target_window' days
    # This is truly future data, not visible at prediction time
    future_returns = data['Adj Close'].shift(-target_window).pct_change(periods=target_window)
    future_volatility = future_returns.rolling(target_window).std()
    
    # Shift to align: row i has features from day i and target from days (i+1) to (i+target_window)
    features['target'] = future_volatility
    
    # Drop rows with NaN
    features = features.dropna()
    
    feature_cols = [col for col in features.columns if col != 'target' and col in 
                    ['return_1d_past', 'return_5d_past', 'vol_5d_past', 'vol_20d_past',
                     'price_to_sma5', 'price_to_sma20', 'volume_ratio']]
    
    X = features[feature_cols]
    y = features['target']
    
    return X, y
