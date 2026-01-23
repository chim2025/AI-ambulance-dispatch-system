# ============================================================
# FILE: training/train_severity_model.py
# ============================================================
import sys
import argparse
import yaml
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import pickle
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_models.severity_classifier import SeverityClassifier
from src.preprocessing.data_loader import create_train_val_test_split
from src.preprocessing.feature_engineering import EmergencyFeatureExtractor
from src.preprocessing.normalization import DataNormalizer
from src.utils.logger import setup_logger
from src.ml_models.model_utils import evaluate_classification
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger(__name__)


def load_emergency_data(filepath, return_X_y=True):
    """Load emergency data and handle severity remapping"""
    df = pd.read_csv(filepath)
    
    logger.info(f"Loaded {len(df)} emergency calls from {filepath}")
    
    # ========== DROP LEAKAGE FEATURES ==========
    # These columns leak information from the future
    leakage_cols = [
        'survival_probability',  # Computed AFTER severity
        'survival_outcome',      # Happens AFTER call
        'dispatch_status',       # Decision based ON severity
        'response_time_label'    # Computed AFTER dispatch
    ]
    
    # Drop leakage columns
    df = df.drop(columns=leakage_cols, errors='ignore')
    logger.info(f"Dropped leakage features: {leakage_cols}")
    # ===========================================
    
    # Check what severity values exist
    if 'severity' in df.columns:
        unique_severities = sorted(df['severity'].unique())
        logger.info(f"Unique severity values in data: {unique_severities}")
        
        # Remap severity to 0-based indexing
        severity_mapping = {val: idx for idx, val in enumerate(unique_severities)}
        logger.info(f"Severity mapping: {severity_mapping}")
        
        reverse_mapping = {idx: val for val, idx in severity_mapping.items()}
        
        df['severity_original'] = df['severity']
        df['severity'] = df['severity'].map(severity_mapping)
        
        logger.info(f"Remapped severity to ML-compatible scale: {sorted(df['severity'].unique())}")
    
    if return_X_y:
        y = df['severity'].values
        X = df.drop(['severity', 'severity_original'], axis=1, errors='ignore')
        return X, y, severity_mapping, reverse_mapping
    
    return df


def train_severity_classifier(config_path='config/model_config.yaml'):
    """Train severity classification model with proper severity handling"""
    
    # Setup logging
    setup_logger('logs/training_severity.log')
    logger.info("Starting severity classifier training...")
    logger.info("="*60)
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    severity_config = config.get('severity_classifier', {})
    
    # Load data with severity remapping
    logger.info("Loading emergency call data...")
    X, y, severity_mapping, reverse_mapping = load_emergency_data(
        'data/raw/emergency_calls.csv', 
        return_X_y=True
    )
    
    # Log class distribution
    unique, counts = np.unique(y, return_counts=True)
    logger.info("\nClass distribution after remapping:")
    for cls, count in zip(unique, counts):
        original_severity = reverse_mapping.get(cls, cls)
        logger.info(f"  Class {cls} (ESI {original_severity}): {count} samples ({count/len(y)*100:.1f}%)")
    
    # Feature extraction
    logger.info("\nExtracting features...")
    feature_extractor = EmergencyFeatureExtractor()
    X_features = feature_extractor.transform(X)
    
    # Drop non-numeric columns
    non_numeric_cols = X_features.select_dtypes(exclude=['number']).columns.tolist()
    if non_numeric_cols:
        logger.info(f"Dropping non-numeric columns: {non_numeric_cols}")
    
    numeric_cols = X_features.select_dtypes(include=['number']).columns
    X_numeric = X_features[numeric_cols]
    
    logger.info(f"Using {len(numeric_cols)} numeric features for training")
    
    # Normalize
    logger.info("Normalizing features...")
    normalizer = DataNormalizer(method='standard')
    X_normalized = normalizer.fit_transform(X_numeric)
    
    # Split data
    logger.info("Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = create_train_val_test_split(
        X_normalized, y, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42
    )
    
    logger.info(f"  Train: {len(X_train)} samples")
    logger.info(f"  Val:   {len(X_val)} samples")
    logger.info(f"  Test:  {len(X_test)} samples")
    
    # Update model params
    num_classes = len(np.unique(y))
    model_params = severity_config.get('params', {})
    model_params['num_class'] = num_classes
    model_params['objective'] = 'multi:softmax'
    
    logger.info(f"\nModel configuration:")
    logger.info(f"  Number of classes: {num_classes}")
    logger.info(f"  Objective: {model_params['objective']}")
    logger.info(f"  Max depth: {model_params.get('max_depth', 6)}")
    logger.info(f"  Learning rate: {model_params.get('learning_rate', 0.1)}")
    logger.info(f"  N estimators: {model_params.get('n_estimators', 200)}")
    
    # Initialize and train model
    classifier = SeverityClassifier(model_params)
    
    # Store mappings in the classifier
    classifier.severity_mapping = severity_mapping
    classifier.reverse_mapping = reverse_mapping
    
    logger.info("\n" + "="*60)
    logger.info("Training model...")
    logger.info("="*60)
    classifier.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on validation set
    logger.info("\n" + "="*60)
    logger.info("Evaluating on validation set...")
    logger.info("="*60)
    y_val_pred = classifier.predict(X_val)
    val_metrics = evaluate_classification(y_val, y_val_pred)
    
    logger.info(f"\nValidation Accuracy: {val_metrics.get('accuracy', 0):.4f}")
    
    # Evaluate on test set
    logger.info("\n" + "="*60)
    logger.info("Evaluating on test set...")
    logger.info("="*60)
    y_pred = classifier.predict(X_test)
    
    # Create target names
    target_names = [f"Severity {reverse_mapping[i]} (Class {i})" for i in sorted(np.unique(y_test))]
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    print("\nConfusion Matrix (Test Set):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    test_metrics = evaluate_classification(y_test, y_pred)
    logger.info(f"\nTest Accuracy: {test_metrics.get('accuracy', 0):.4f}")
    
    # Feature importance
    logger.info("\n" + "="*60)
    logger.info("Feature Importance Analysis")
    logger.info("="*60)
    try:
        importance = classifier.get_feature_importance()
        logger.info(f"\nTop 15 most important features:")
        print(importance.head(15).to_string(index=False))
    except Exception as e:
        logger.warning(f"Could not compute feature importance: {e}")
    
    # ========================================
    # SAVE MODELS (CORRECTED - NO DICT ISSUES)
    # ========================================
    logger.info("\n" + "="*60)
    logger.info("Saving models...")
    logger.info("="*60)
    
    Path('models/saved_models').mkdir(parents=True, exist_ok=True)
    
    # Save the ENTIRE SeverityClassifier object directly
    with open('models/saved_models/severity_classifier.pkl', 'wb') as f:
        pickle.dump(classifier, f)
    logger.info(" Saved severity_classifier.pkl (complete object)")
    
    # Save the scaler object directly (not dict)
    with open('models/saved_models/severity_normalizer.pkl', 'wb') as f:
        pickle.dump(normalizer.scaler, f)
    logger.info(" Saved severity_normalizer.pkl (scaler object)")
    
    # Save feature extractor
    with open('models/saved_models/feature_extractor.pkl', 'wb') as f:
        pickle.dump(feature_extractor, f)
    logger.info(" Saved feature_extractor.pkl")
    
    # Save severity mappings for reference
    mapping_info = {
        'severity_mapping': {int(k): int(v) for k, v in severity_mapping.items()},
        'reverse_mapping': {int(k): int(v) for k, v in reverse_mapping.items()},
        'num_classes': int(num_classes),
        'class_names': target_names
    }
    with open('models/saved_models/severity_mappings.json', 'w') as f:
        json.dump(mapping_info, f, indent=2)
    logger.info(" Saved severity_mappings.json")
    
    logger.info("\n" + "="*60)
    logger.info(" TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("="*60)
    logger.info("\nModel Performance Summary:")
    logger.info(f"  Validation Accuracy: {val_metrics.get('accuracy', 0):.4f}")
    logger.info(f"  Test Accuracy:       {test_metrics.get('accuracy', 0):.4f}")
    logger.info(f"  Number of Features:  {len(numeric_cols)}")
    logger.info(f"  Training Samples:    {len(X_train)}")
    logger.info("\nFiles saved in: models/saved_models/")
    logger.info("   severity_classifier.pkl")
    logger.info("   severity_normalizer.pkl")
    logger.info("   feature_extractor.pkl")
    logger.info("   severity_mappings.json")
    logger.info("="*60)
    
    return classifier, test_metrics, severity_mapping, reverse_mapping


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train severity classifier')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Path to configuration file')
    args = parser.parse_args()
    
    try:
        classifier, metrics, severity_mapping, reverse_mapping = train_severity_classifier(args.config)
        
        print("\n" + "="*60)
        print(" SUCCESS! Model trained and saved.")
        print("="*60)
        print("\nSeverity Mapping (for reference):")
        print("  Medical ESI -> ML Model")
        for medical, ml in severity_mapping.items():
            print(f"    Severity {medical} -> Class {ml}")
        print("\nFiles saved in: models/saved_models/")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise