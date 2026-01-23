# ============================================================
# FILE: src/ml_models/severity_classifier.py
# ============================================================

import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import logging

logger = logging.getLogger(__name__)


class SeverityClassifier:
    """
    Emergency severity classification model
    
    Handles conversion between medical ESI severity scale and ML model classes:
    - Medical ESI: 2, 3, 4, 5 (where 5 = most severe)
    - ML Classes: 0, 1, 2, 3 (0-indexed for XGBoost)
    """
    
    def __init__(self, model_params=None):
        self.model = None
        self.label_encoders = {}
        self.feature_names = []
        self.severity_mapping = {}  # ESI -> ML class
        self.reverse_mapping = {}   # ML class -> ESI
        
        self.params = model_params or {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'objective': 'multi:softmax',
            'num_class': 4,
            'eval_metric': 'mlogloss',
            'random_state': 42
        }
        
    def preprocess_data(self, df, fit=True):
        """Prepare emergency call data for training"""
        df = df.copy()
        
        # Extract features from call transcripts using NLP
        if 'transcript' in df.columns:
            df['has_chest_pain'] = df['transcript'].str.contains(
                'chest|heart', case=False, na=False
            ).astype(int)
            df['has_breathing_issue'] = df['transcript'].str.contains(
                'breath|chok|air', case=False, na=False
            ).astype(int)
            df['has_consciousness_issue'] = df['transcript'].str.contains(
                'unconscious|faint|pass|unresponsive', case=False, na=False
            ).astype(int)
            df['has_bleeding'] = df['transcript'].str.contains(
                'blood|bleed', case=False, na=False
            ).astype(int)
            df['has_cardiac_keywords'] = df['transcript'].str.contains(
                'cardiac|arrest|heart attack', case=False, na=False
            ).astype(int)
            df['has_stroke_keywords'] = df['transcript'].str.contains(
                'stroke|face droop|slurred', case=False, na=False
            ).astype(int)
        
        # Time-based features
        if 'call_time' in df.columns:
            df['call_time'] = pd.to_datetime(df['call_time'])
            df['hour'] = df['call_time'].dt.hour
            df['day_of_week'] = df['call_time'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['is_rush_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
            df['is_night'] = df['hour'].between(22, 6).astype(int)
        
        # Encode categorical variables
        categorical_cols = ['location_type', 'caller_relationship']
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    if col in self.label_encoders:
                        df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train severity classification model"""
        logger.info("Training severity classifier...")
        
        # Store feature names
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = X_train.columns.tolist()
            X_train = X_train.values
        
        if X_val is not None and isinstance(X_val, pd.DataFrame):
            X_val = X_val.values
        
        # Verify classes are 0-indexed
        unique_classes = np.unique(y_train)
        logger.info(f"Training on classes: {unique_classes}")
        
        if not np.array_equal(unique_classes, np.arange(len(unique_classes))):
            logger.warning(
                f"Classes are not 0-indexed! Found: {unique_classes}, "
                f"Expected: {np.arange(len(unique_classes))}"
            )
        
        # Update num_class parameter
        num_classes = len(unique_classes)
        if self.params.get('num_class') != num_classes:
            logger.info(f"Updating num_class from {self.params.get('num_class')} to {num_classes}")
            self.params['num_class'] = num_classes
        
        # Handle class imbalance
        class_counts = np.bincount(y_train)
        logger.info(f"Class distribution: {class_counts}")
        
        # Calculate sample weights for imbalanced classes
        total_samples = len(y_train)
        class_weights = total_samples / (num_classes * class_counts)
        sample_weights = class_weights[y_train]
        
        logger.info(f"Class weights: {class_weights}")
        
        # Create and train model
        self.model = xgb.XGBClassifier(**self.params)
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            sample_weight=sample_weights,
            eval_set=eval_set,
            verbose=False  # Set to True for detailed training logs
        )
        
        logger.info("Training completed")
        return self
    
    def predict(self, X):
        """Predict severity level (returns ML class indices)"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self.model.predict(X)
    
    def predict_medical_severity(self, X):
        """
        Predict severity and convert to medical ESI scale
        Returns: array of medical severity values (2, 3, 4, 5)
        """
        ml_predictions = self.predict(X)
        
        if not self.reverse_mapping:
            logger.warning("No reverse mapping available. Returning ML class predictions.")
            return ml_predictions
        
        # Convert ML classes back to medical severity
        medical_predictions = np.array([
            self.reverse_mapping.get(pred, pred) 
            for pred in ml_predictions
        ])
        
        return medical_predictions
    
    def predict_with_confidence(self, X):
        """Predict severity with probability scores"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        probabilities = self.model.predict_proba(X)
        predictions = self.model.predict(X)
        confidence = np.max(probabilities, axis=1)
        
        # Also provide medical severity if mapping available
        medical_predictions = None
        if self.reverse_mapping:
            medical_predictions = np.array([
                self.reverse_mapping.get(pred, pred) 
                for pred in predictions
            ])
        
        return {
            'predictions': predictions,  # ML classes
            'medical_severity': medical_predictions,  # Medical ESI values
            'confidence': confidence,
            'probabilities': probabilities
        }
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        # Create target names
        if self.reverse_mapping:
            target_names = [
                f"Severity {self.reverse_mapping.get(i, i)} (Class {i})" 
                for i in sorted(np.unique(y_test))
            ]
        else:
            target_names = [f"Class {i}" for i in sorted(np.unique(y_test))]
        
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, target_names=target_names))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, predictions)
        print(cm)
        
        # Print confusion matrix with labels
        print("\nConfusion Matrix (with labels):")
        print(f"{'':10s}", end='')
        for i in sorted(np.unique(y_test)):
            print(f"Pred {i:2d}", end='  ')
        print()
        for i, row in enumerate(cm):
            true_label = sorted(np.unique(y_test))[i]
            print(f"True {true_label:2d}   ", end='')
            for val in row:
                print(f"{val:6d}", end='  ')
            print()
        
        return classification_report(y_test, predictions, output_dict=True)
    
    def get_feature_importance(self, top_n=None):
        """Get feature importance scores"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        importance = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names if self.feature_names else [f'feature_{i}' for i in range(len(importance))],
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        if top_n:
            feature_importance = feature_importance.head(top_n)
        
        return feature_importance
    
    def save(self, filepath):
        """Save model to disk"""
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'params': self.params,
            'severity_mapping': self.severity_mapping,
            'reverse_mapping': self.reverse_mapping
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        self.params = model_data['params']
        self.severity_mapping = model_data.get('severity_mapping', {})
        self.reverse_mapping = model_data.get('reverse_mapping', {})
        logger.info(f"Model loaded from {filepath}")
        
        if self.severity_mapping:
            logger.info(f"Severity mapping loaded: {self.severity_mapping}")
        
        return self
