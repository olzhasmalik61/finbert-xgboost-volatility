import xgboost as xgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import json


class VolatilityPredictor:
    """
    XGBoost model for volatility prediction.
    Uses price-based features and sentiment indicators.
    Prevents data leakage by using only past data for features.
    """
    
    def __init__(self, random_state=42):
        """Initialize XGBoost model with conservative hyperparameters."""
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            random_state=random_state,
            objective='reg:squarederror',
            verbosity=0
        )
        self.feature_names = None
        self.scaler = None
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train XGBoost model on features and target.
        Features should only contain past/lagged data (no look-ahead bias).
        
        Args:
            X: Feature DataFrame (must not include future data)
            y: Target volatility Series
            test_size: Proportion for train/test split
            random_state: Seed for reproducibility
        
        Returns:
            Dictionary with training metrics
        """
        self.feature_names = X.columns.tolist()
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train model
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Evaluate
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)
        
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        
        metrics = {
            'train_r2': round(float(train_r2), 4),
            'test_r2': round(float(test_r2), 4),
            'train_rmse': round(float(train_rmse), 6),
            'test_rmse': round(float(test_rmse), 6),
            'train_mae': round(float(train_mae), 6),
            'test_mae': round(float(test_mae), 6),
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
            'n_features': len(self.feature_names)
        }
        
        return metrics
    
    def predict(self, X):
        """
        Make volatility predictions on new data.
        
        Args:
            X: Feature DataFrame with same columns as training data
        
        Returns:
            Array of predictions
        """
        return self.model.predict(X)
    
    def get_feature_importance(self):
        """
        Get feature importance scores from the trained model.
        
        Returns:
            DataFrame sorted by importance
        """
        importance_scores = self.model.get_booster().get_score(importance_type='gain')
        
        # Map feature indices to names
        feature_imp = pd.DataFrame({
            'feature': [self.feature_names[int(f.replace('f', ''))] if f.startswith('f') else f 
                       for f in importance_scores.keys()],
            'importance': list(importance_scores.values())
        }).sort_values('importance', ascending=False)
        
        return feature_imp
    
    def save_model(self, filepath):
        """Save trained model to disk."""
        self.model.save_model(filepath)
    
    def load_model(self, filepath):
        """Load trained model from disk."""
        self.model.load_model(filepath)


if __name__ == "__main__":
    from data_fetcher import fetch_data, create_dataset
    
    print("Fetching historical data...")
    data = fetch_data(ticker="AAPL", period="2y")
    
    print("Creating dataset (no data leakage)...")
    X, y = create_dataset(data, target_window=5)
    
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Features: {X.columns.tolist()}")
    print(f"Target (volatility) range: [{y.min():.4f}, {y.max():.4f}]")
    
    print("\nTraining XGBoost model...")
    model = VolatilityPredictor()
    metrics = model.train(X, y, test_size=0.2)
    
    print("\nTraining Results:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\nFeature Importance:")
    feature_imp = model.get_feature_importance()
    print(feature_imp.to_string())
    
    # Save metrics
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\nMetrics saved to metrics.json")
