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
    """Emergency severity classification model"""
    
    def __init__(self, model_params=None):
        self.model = None
        self.label_encoders = {}
        self.feature_names = []
        self.params = model_params or {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'objective': 'multi:softmax',
            'num_class': 4,
            'eval_metric': 'mlogloss'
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
        
        # Handle class imbalance
        class_weights = np.bincount(y_train)
        weight_ratio = class_weights[0] / class_weights[-1] if class_weights[-1] > 0 else 1.0
        
        self.params['scale_pos_weight'] = weight_ratio
        
        # Create and train model
        self.model = xgb.XGBClassifier(**self.params)
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=True
        )
        
        logger.info("Training completed")
        return self
    
    def predict(self, X):
        """Predict severity level"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self.model.predict(X)
    
    def predict_with_confidence(self, X):
        """Predict severity with probability scores"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        probabilities = self.model.predict_proba(X)
        predictions = self.model.predict(X)
        confidence = np.max(probabilities, axis=1)
        
        return {
            'predictions': predictions,
            'confidence': confidence,
            'probabilities': probabilities
        }
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, 
                                   target_names=['Low', 'Medium', 'High', 'Critical']))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))
        
        return classification_report(y_test, predictions, output_dict=True)
    
    def get_feature_importance(self):
        """Get feature importance scores"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        importance = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def save(self, filepath):
        """Save model to disk"""
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'params': self.params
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
        logger.info(f"Model loaded from {filepath}")
        return self
