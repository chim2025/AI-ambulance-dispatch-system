# ============================================================
# FILE: training/train_severity_model.py
# ============================================================

import sys
import argparse
import yaml
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_models.severity_classifier import SeverityClassifier
from src.preprocessing.data_loader import load_emergency_data, create_train_val_test_split
from src.preprocessing.feature_engineering import EmergencyFeatureExtractor
from src.preprocessing.normalization import DataNormalizer
from src.utils.logger import setup_logger
from src.ml_models.model_utils import evaluate_classification

logger = logging.getLogger(__name__)


def train_severity_classifier(config_path='config/model_config.yaml'):
    """Train severity classification model"""
    
    # Setup logging
    setup_logger('logs/training_severity.log')
    logger.info("Starting severity classifier training...")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    severity_config = config.get('severity_classifier', {})
    
    # Load data
    X, y = load_emergency_data('data/raw/emergency_calls.csv', return_X_y=True)
    
    # Feature extraction
    logger.info("Extracting features...")
    feature_extractor = EmergencyFeatureExtractor()
    X_features = feature_extractor.transform(X)
    
    # Drop non-numeric columns
    numeric_cols = X_features.select_dtypes(include=['number']).columns
    X_numeric = X_features[numeric_cols]
    
    # Normalize
    normalizer = DataNormalizer(method='standard')
    X_normalized = normalizer.fit_transform(X_numeric)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = create_train_val_test_split(
        X_normalized, y, train_size=0.7, val_size=0.15, test_size=0.15
    )
    
    # Initialize and train model
    model_params = severity_config.get('params', {})
    classifier = SeverityClassifier(model_params)
    
    logger.info("Training model...")
    classifier.train(X_train, y_train, X_val, y_val)
    
    # Evaluate
    logger.info("Evaluating on test set...")
    y_pred = classifier.predict(X_test)
    metrics = evaluate_classification(y_test, y_pred)
    
    # Feature importance
    importance = classifier.get_feature_importance()
    logger.info(f"\nTop 10 important features:\n{importance.head(10)}")
    
    # Save model
    classifier.save('models/saved_models/severity_classifier.pkl')
    normalizer.save('models/saved_models/severity_normalizer.pkl')
    
    logger.info("Training completed!")
    
    return classifier, metrics


def load_emergency_data(filepath, return_X_y=True):
    """Helper to load data compatible with feature extractor"""
    import pandas as pd
    df = pd.read_csv(filepath)
    
    if return_X_y:
        y = df['severity'].values
        X = df.drop('severity', axis=1)
        return X, y
    
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train severity classifier')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Path to configuration file')
    args = parser.parse_args()
    
    train_severity_classifier(args.config)


