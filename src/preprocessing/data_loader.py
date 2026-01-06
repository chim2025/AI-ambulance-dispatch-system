# ============================================================
# FILE: src/preprocessing/data_loader.py
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def load_emergency_data(filepath: str, test_size: float = 0.2) -> Tuple:
    """
    Load and split emergency call data
    
    Args:
        filepath: Path to CSV file
        test_size: Fraction of data for testing
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    logger.info(f"Loading emergency data from {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Separate features and labels
    if 'severity' in df.columns:
        y = df['severity'].values
        X = df.drop('severity', axis=1)
    else:
        raise ValueError("Dataset must contain 'severity' column")
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    logger.info(f"Loaded {len(X)} samples: {len(X_train)} train, {len(X_test)} test")
    
    return X_train, X_test, y_train, y_test


def load_traffic_data(filepath: str, sequence_length: int = 12) -> Tuple:
    """
    Load traffic data and create sequences for time series prediction
    
    Args:
        filepath: Path to CSV file
        sequence_length: Length of input sequences
    
    Returns:
        sequences, targets (numpy arrays)
    """
    logger.info(f"Loading traffic data from {filepath}")
    
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    # Group by segment
    sequences = []
    targets = []
    
    for segment_id in df['segment_id'].unique():
        segment_data = df[df['segment_id'] == segment_id].copy()
        
        # Extract features
        features = segment_data[[
            'average_speed', 'congestion_level', 'hour', 
            'day_of_week', 'is_weekend'
        ]].values
        
        # Create sequences
        for i in range(len(features) - sequence_length):
            seq = features[i:i + sequence_length]
            target = segment_data['travel_time'].iloc[i + sequence_length]
            
            sequences.append(seq)
            targets.append(target)
    
    logger.info(f"Created {len(sequences)} sequences of length {sequence_length}")
    
    return np.array(sequences), np.array(targets)


def load_hospital_data(filepath: str) -> pd.DataFrame:
    """Load hospital data"""
    logger.info(f"Loading hospital data from {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Parse specialties
    if 'specialties' in df.columns:
        df['specialties'] = df['specialties'].apply(lambda x: x.split(','))
    
    return df


def create_train_val_test_split(X, y, train_size=0.7, val_size=0.15, test_size=0.15):
    """
    Create train/validation/test split
    
    Args:
        X: Features
        y: Labels
        train_size: Fraction for training
        val_size: Fraction for validation
        test_size: Fraction for testing
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    from sklearn.model_selection import train_test_split
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Second split: separate train and validation
    val_ratio = val_size / (train_size + val_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
    )
    
    logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

