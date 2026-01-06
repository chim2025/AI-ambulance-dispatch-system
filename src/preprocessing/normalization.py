# ============================================================
# FILE: src/preprocessing/normalization.py
# ============================================================

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import pickle
import logging

logger = logging.getLogger(__name__)


class DataNormalizer:
    """Normalize/standardize data"""
    
    def __init__(self, method='standard'):
        """
        Args:
            method: 'standard', 'minmax', or 'robust'
        """
        self.method = method
        self.scaler = None
        self.feature_names = None
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def fit(self, X, feature_names=None):
        """Fit scaler to data"""
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        else:
            self.feature_names = feature_names
        
        self.scaler.fit(X)
        logger.info(f"Fitted {self.method} scaler on {X.shape[1]} features")
        
        return self
    
    def transform(self, X):
        """Transform data"""
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        is_dataframe = isinstance(X, pd.DataFrame)
        
        if is_dataframe:
            X_values = X.values
        else:
            X_values = X
        
        X_scaled = self.scaler.transform(X_values)
        
        if is_dataframe and self.feature_names:
            return pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)
        
        return X_scaled
    
    def fit_transform(self, X, feature_names=None):
        """Fit and transform in one step"""
        self.fit(X, feature_names)
        return self.transform(X)
    
    def inverse_transform(self, X):
        """Inverse transform (denormalize)"""
        if self.scaler is None:
            raise ValueError("Scaler not fitted.")
        
        is_dataframe = isinstance(X, pd.DataFrame)
        
        if is_dataframe:
            X_values = X.values
        else:
            X_values = X
        
        X_original = self.scaler.inverse_transform(X_values)
        
        if is_dataframe and self.feature_names:
            return pd.DataFrame(X_original, columns=self.feature_names, index=X.index)
        
        return X_original
    
    def save(self, filepath):
        """Save scaler"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'method': self.method,
                'feature_names': self.feature_names
            }, f)
        logger.info(f"Scaler saved to {filepath}")
    
    def load(self, filepath):
        """Load scaler"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.scaler = data['scaler']
        self.method = data['method']
        self.feature_names = data['feature_names']
        logger.info(f"Scaler loaded from {filepath}")
        
        return self


def normalize_categorical(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """One-hot encode categorical columns"""
    logger.info(f"One-hot encoding {len(columns)} categorical columns")
    
    result_df = df.copy()
    result_df = pd.get_dummies(result_df, columns=columns, drop_first=True)
    
    logger.info(f"Encoding complete: {len(result_df.columns)} total columns")
    
    return result_df


def handle_missing_values(df: pd.DataFrame, strategy='mean') -> pd.DataFrame:
    """Handle missing values"""
    logger.info(f"Handling missing values with strategy: {strategy}")
    
    result_df = df.copy()
    
    if strategy == 'mean':
        result_df = result_df.fillna(result_df.mean())
    elif strategy == 'median':
        result_df = result_df.fillna(result_df.median())
    elif strategy == 'forward_fill':
        result_df = result_df.fillna(method='ffill')
    elif strategy == 'drop':
        result_df = result_df.dropna()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    return result_df
