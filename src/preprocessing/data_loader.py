# ============================================================
# FILE: src/preprocessing/data_loader.py (ADD THESE FUNCTIONS)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


def load_emergency_data(filepath, return_X_y=True):
    """
    Load emergency call data from CSV
    
    Args:
        filepath: Path to emergency_calls.csv
        return_X_y: If True, return (X, y) tuple. If False, return full dataframe
    
    Returns:
        If return_X_y=True: (X, y) where X is features and y is target
        If return_X_y=False: Full dataframe
    """
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} emergency calls from {filepath}")
    
    if return_X_y:
        if 'severity' not in df.columns:
            raise ValueError("'severity' column not found in data")
        
        y = df['severity'].values
        X = df.drop('severity', axis=1)
        
        return X, y
    
    return df


def create_train_val_test_split(X, y, train_size=0.7, val_size=0.15, test_size=0.15, 
                                 random_state=42, stratify=True):
    """
    Split data into train, validation, and test sets
    
    Args:
        X: Features (numpy array or pandas DataFrame)
        y: Target labels (numpy array)
        train_size: Proportion for training set
        val_size: Proportion for validation set
        test_size: Proportion for test set
        random_state: Random seed for reproducibility
        stratify: Whether to stratify split based on target distribution
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # Validate split sizes
    total = train_size + val_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split sizes must sum to 1.0, got {total}")
    
    # First split: train + val vs test
    test_size_adjusted = test_size / total
    stratify_arg = y if stratify else None
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=test_size_adjusted,
        random_state=random_state,
        stratify=stratify_arg
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (train_size + val_size)
    stratify_arg = y_temp if stratify else None
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=stratify_arg
    )
    
    logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Log class distribution
    if len(np.unique(y)) < 20:  # Only for classification with reasonable number of classes
        logger.info("Class distribution:")
        logger.info(f"  Train: {np.bincount(y_train)}")
        logger.info(f"  Val:   {np.bincount(y_val)}")
        logger.info(f"  Test:  {np.bincount(y_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_hospital_data(filepath):
    """Load hospital data"""
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} hospitals from {filepath}")
    return df


def load_traffic_data(filepath):
    """Load traffic data"""
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} traffic records from {filepath}")
    return df
