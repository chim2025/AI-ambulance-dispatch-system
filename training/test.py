import pandas as pd
import pickle
from src.preprocessing.feature_engineering import EmergencyFeatureExtractor
from src.preprocessing.normalization import DataNormalizer

# 1. Load saved model
with open('models/saved_models/severity_classifier.pkl', 'rb') as f:
    classifier = pickle.load(f)

# 2. Load feature extractor and normalizer
feature_extractor = pickle.load(open('models/saved_models/feature_extractor.pkl', 'rb'))
normalizer = DataNormalizer()
normalizer.load('models/saved_models/severity_normalizer.pkl')

# 3. Example new data from frontend
new_data = pd.DataFrame({
    'transcript': [
        'patient collapsed, not breathing',
        'minor cut on hand, bleeding stopped'
    ],
    'age': [45, 30],
    'call_time': pd.to_datetime(['2026-01-15 10:15', '2026-01-15 10:20']),
    'location_type': ['residential', 'residential'],
    'caller_relationship': ['family', 'self']
})

# 4. Feature extraction
X_features = feature_extractor.transform(new_data)

# Keep only numeric columns for the model
numeric_cols = X_features.select_dtypes(include=['number']).columns
X_numeric = X_features[numeric_cols]

# 5. Normalize
X_normalized = normalizer.transform(X_numeric)

# 6. Predict urgency / severity
results = classifier.predict_with_confidence(X_normalized)

# 7. Print predictions
for i, row in new_data.iterrows():
    print(f"Transcript: {row['transcript']}")
    print(f"Predicted Medical ESI: {results['medical_severity'][i]}")
    print(f"Predicted ML Class: {results['predictions'][i]}")
    print(f"Confidence: {results['confidence'][i]:.2f}")
    print("-"*40)
