# ============================================================
# FILE: utils/model_loader.py
# ============================================================
"""
Simple, reliable model loader
No dict issues, no reconstruction needed
"""

import pickle
import json
from pathlib import Path


def load_severity_model(model_dir='models/saved_models'):
    """
    Load all model artifacts - simple and reliable
    
    Returns:
        classifier, normalizer, feature_extractor, mappings
    """
    model_dir = Path(model_dir)
    
    print("Loading trained model...")
    
    # Load classifier (complete object with all methods)
    with open(model_dir / 'severity_classifier.pkl', 'rb') as f:
        classifier = pickle.load(f)
    
    # Load normalizer (scaler object)
    with open(model_dir / 'severity_normalizer.pkl', 'rb') as f:
        normalizer = pickle.load(f)
    
    # Load feature extractor
    with open(model_dir / 'feature_extractor.pkl', 'rb') as f:
        feature_extractor = pickle.load(f)
    
    # Load mappings
    with open(model_dir / 'severity_mappings.json', 'r') as f:
        mappings = json.load(f)
    
    print(" Model loaded successfully!")
    print(f"   - Severity mapping: {mappings['severity_mapping']}")
    print(f"   - Number of classes: {mappings['num_classes']}")
    
    return classifier, normalizer, feature_extractor, mappings