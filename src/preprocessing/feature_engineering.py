# ============================================================
# FILE: src/preprocessing/feature_engineering.py
# ============================================================

import pandas as pd
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class EmergencyFeatureExtractor:
    """Extract features from emergency call data"""
    
    def __init__(self):
        self.symptom_keywords = {
            'cardiac': ['chest', 'heart', 'cardiac', 'angina'],
            'respiratory': ['breath', 'breathing', 'chok', 'asthma', 'air'],
            'neurological': ['unconscious', 'faint', 'seizure', 'stroke', 'head'],
            'trauma': ['accident', 'fall', 'injury', 'broken', 'fracture'],
            'bleeding': ['blood', 'bleed', 'hemorrhage'],
            'allergic': ['allergy', 'allergic', 'anaphyl', 'swelling']
        }
    
    def extract_text_features(self, transcript: str) -> dict:
        """Extract features from call transcript"""
        transcript_lower = transcript.lower()
        
        features = {}
        
        # Check for symptom categories
        for category, keywords in self.symptom_keywords.items():
            features[f'has_{category}'] = any(
                keyword in transcript_lower for keyword in keywords
            )
        
        # Urgency indicators
        urgency_words = ['emergency', 'urgent', 'critical', 'dying', 'help', 'hurry']
        features['urgency_score'] = sum(
            word in transcript_lower for word in urgency_words
        )
        
        # Length indicators
        features['transcript_length'] = len(transcript)
        features['word_count'] = len(transcript.split())
        
        return features
    
    def extract_temporal_features(self, timestamp: datetime) -> dict:
        """Extract time-based features"""
        features = {
            'hour': timestamp.hour,
            'day_of_week': timestamp.weekday(),
            'day_of_month': timestamp.day,
            'month': timestamp.month,
            'is_weekend': timestamp.weekday() >= 5,
            'is_business_hours': 9 <= timestamp.hour <= 17,
            'is_rush_hour': timestamp.hour in [7, 8, 9, 17, 18, 19],
            'is_night': timestamp.hour >= 22 or timestamp.hour <= 6,
            'quarter': (timestamp.month - 1) // 3 + 1
        }
        
        return features
    
    def extract_location_features(self, lat: float, lon: float, 
                                  location_type: str) -> dict:
        """Extract location-based features"""
        features = {
            'latitude': lat,
            'longitude': lon,
            'location_type': location_type,
            # Distance from city center (example)
            'distance_from_center': np.sqrt(
                (lat - 6.5) ** 2 + (lon - 3.4) ** 2
            )
        }
        
        return features
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform entire dataframe"""
        logger.info("Extracting features from emergency data...")
        
        result_df = df.copy()
        
        # Text features
        if 'transcript' in df.columns:
            text_features = df['transcript'].apply(self.extract_text_features)
            text_df = pd.DataFrame(text_features.tolist())
            result_df = pd.concat([result_df, text_df], axis=1)
        
        # Temporal features
        if 'call_time' in df.columns:
            result_df['call_time'] = pd.to_datetime(result_df['call_time'])
            temporal_features = result_df['call_time'].apply(
                self.extract_temporal_features
            )
            temporal_df = pd.DataFrame(temporal_features.tolist())
            result_df = pd.concat([result_df, temporal_df], axis=1)
        
        # Location features
        if all(col in df.columns for col in ['latitude', 'longitude', 'location_type']):
            location_features = df.apply(
                lambda row: self.extract_location_features(
                    row['latitude'], row['longitude'], row['location_type']
                ), axis=1
            )
            location_df = pd.DataFrame(location_features.tolist())
            result_df = pd.concat([result_df, location_df], axis=1)
        
        logger.info(f"Feature extraction complete: {len(result_df.columns)} features")
        
        return result_df


class TrafficFeatureExtractor:
    """Extract features from traffic data"""
    
    def __init__(self):
        pass
    
    def add_lag_features(self, df: pd.DataFrame, columns: list, 
                        lags: list = [1, 2, 3]) -> pd.DataFrame:
        """Add lagged features for time series"""
        result_df = df.copy()
        
        for col in columns:
            for lag in lags:
                result_df[f'{col}_lag_{lag}'] = result_df[col].shift(lag)
        
        return result_df
    
    def add_rolling_features(self, df: pd.DataFrame, columns: list,
                           windows: list = [3, 6, 12]) -> pd.DataFrame:
        """Add rolling window statistics"""
        result_df = df.copy()
        
        for col in columns:
            for window in windows:
                result_df[f'{col}_rolling_mean_{window}'] = (
                    result_df[col].rolling(window=window).mean()
                )
                result_df[f'{col}_rolling_std_{window}'] = (
                    result_df[col].rolling(window=window).std()
                )
        
        return result_df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform traffic data"""
        logger.info("Extracting traffic features...")
        
        result_df = df.copy()
        
        # Add lag features
        result_df = self.add_lag_features(
            result_df, 
            ['average_speed', 'congestion_level'],
            lags=[1, 2, 3, 6, 12]
        )
        
        # Add rolling statistics
        result_df = self.add_rolling_features(
            result_df,
            ['average_speed', 'congestion_level'],
            windows=[3, 6, 12]
        )
        
        # Remove rows with NaN (from lag/rolling)
        result_df = result_df.dropna()
        
        logger.info(f"Traffic feature extraction complete: {len(result_df.columns)} features")
        
        return result_df

