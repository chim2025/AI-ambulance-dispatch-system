# ============================================================
# FILE: tests/test_ml_models.py
# ============================================================

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_models.severity_classifier import SeverityClassifier


def test_severity_classifier():
    """Test severity classifier"""
    
    # Create sample data
    data = pd.DataFrame({
        'transcript': [
            'chest pain emergency',
            'broken arm need help',
            'patient unconscious'
        ],
        'age': [65, 30, 50],
        'call_time': pd.date_range('2023-01-01', periods=3),
        'location_type': ['residential', 'street', 'commercial'],
        'caller_relationship': ['self', 'bystander', 'family']
    })
    
    labels = np.array([2, 1, 3])
    
    # Initialize and train
    classifier = SeverityClassifier()
    data_processed = classifier.preprocess_data(data, fit=True)
    
    # Check preprocessing
    assert 'has_chest_pain' in data_processed.columns
    assert 'hour' in data_processed.columns
    
    # Train model
    feature_cols = [col for col in data_processed.columns 
                   if col not in ['transcript', 'call_time']]
    X = data_processed[feature_cols]
    
    classifier.train(X, labels)
    
    # Predict
    predictions = classifier.predict(X)
    assert len(predictions) == len(labels)


if __name__ == '__main__':
    pytest.main([__file__])