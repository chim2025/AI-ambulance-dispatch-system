# ============================================================
# FILE: api/severity_api.py
# ============================================================
"""
Simple Flask API for Severity Prediction
Exposes the trained model as a REST API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import json
import pandas as pd
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for web requests

# Global model variables
MODEL_DIR = Path('models/saved_models')
predictor = None


class SeverityPredictor:
    """Lightweight predictor for API use"""
    
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.load_model()
    
    def load_model(self):
        """Load all model artifacts"""
        print("Loading model...")
        
        with open(self.model_dir / 'severity_classifier.pkl', 'rb') as f:
            self.classifier = pickle.load(f)
        
        with open(self.model_dir / 'severity_normalizer.pkl', 'rb') as f:
            self.normalizer = pickle.load(f)
        
        with open(self.model_dir / 'feature_extractor.pkl', 'rb') as f:
            self.feature_extractor = pickle.load(f)
        
        with open(self.model_dir / 'severity_mappings.json', 'r') as f:
            self.mappings = json.load(f)
        
        print("✅ Model loaded!")
    
    def predict(self, call_data):
        """Make prediction for a single call"""
        # Convert to DataFrame
        df = pd.DataFrame([call_data])
        
        # Extract features
        df_features = self.feature_extractor.transform(df)
        
        # Select numeric columns
        numeric_cols = df_features.select_dtypes(include=['number']).columns
        df_numeric = df_features[numeric_cols]
        
        # Normalize
        X = self.normalizer.transform(df_numeric)
        
        # Predict
        result = self.classifier.predict_with_confidence(X)
        
        return {
            'medical_severity': int(result['medical_severity'][0]),
            'confidence': float(result['confidence'][0]),
            'probabilities': [float(p) for p in result['probabilities'][0]],
            'ml_class': int(result['ml_class'][0])
        }


def get_severity_label(severity):
    """Get human-readable label"""
    labels = {
        2: 'Less Urgent',
        3: 'Urgent',
        4: 'Emergent',
        5: 'Life-Threatening'
    }
    return labels.get(severity, 'Unknown')


def get_dispatch_recommendation(severity):
    """Get dispatch recommendation"""
    recommendations = {
        5: {
            'priority': 'IMMEDIATE',
            'response_time': '0-5 minutes',
            'ambulance_required': True,
            'notes': 'Life-threatening emergency. Dispatch immediately.'
        },
        4: {
            'priority': 'HIGH',
            'response_time': '5-10 minutes',
            'ambulance_required': True,
            'notes': 'Emergent situation. Quick response needed.'
        },
        3: {
            'priority': 'MEDIUM',
            'response_time': '10-30 minutes',
            'ambulance_required': True,
            'notes': 'Urgent but stable. Standard dispatch.'
        },
        2: {
            'priority': 'LOW',
            'response_time': '30-60 minutes',
            'ambulance_required': False,
            'notes': 'Less urgent. Evaluate if ambulance needed.'
        }
    }
    return recommendations.get(severity, recommendations[2])


@app.before_request
def initialize():
    """Initialize model on first request"""
    global predictor
    if predictor is None:
        predictor = SeverityPredictor(MODEL_DIR)


@app.route('/')
def home():
    """API home page"""
    return jsonify({
        'service': 'Emergency Severity Prediction API',
        'version': '1.0',
        'status': 'running',
        'endpoints': {
            '/health': 'Health check',
            '/predict': 'Predict severity (POST)',
            '/batch_predict': 'Batch prediction (POST)',
            '/info': 'Model information'
        }
    })


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict severity for a single emergency call
    
    Required fields:
    - transcript: Call transcript text
    - call_time: Call timestamp (YYYY-MM-DD HH:MM:SS)
    - caller_relationship: Relationship to patient
    - location_type: Type of location
    - latitude: Call latitude
    - longitude: Call longitude
    - age: Patient age
    """
    try:
        # Get request data
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'transcript', 'call_time', 'caller_relationship', 
            'location_type', 'latitude', 'longitude'
        ]
        
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {missing_fields}'
            }), 400
        
        # Set defaults
        if 'age' not in data:
            data['age'] = 50
        
        # Make prediction
        result = predictor.predict(data)
        
        # Add human-readable info
        severity = result['medical_severity']
        result['severity_label'] = get_severity_label(severity)
        result['dispatch_recommendation'] = get_dispatch_recommendation(severity)
        result['timestamp'] = datetime.now().isoformat()
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict severity for multiple calls
    
    Request body: JSON array of call objects
    """
    try:
        # Get request data
        calls = request.get_json()
        
        if not isinstance(calls, list):
            return jsonify({
                'error': 'Expected array of call objects'
            }), 400
        
        # Make predictions
        results = []
        for call_data in calls:
            result = predictor.predict(call_data)
            severity = result['medical_severity']
            result['severity_label'] = get_severity_label(severity)
            result['dispatch_recommendation'] = get_dispatch_recommendation(severity)
            results.append(result)
        
        return jsonify({
            'predictions': results,
            'count': len(results),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500


@app.route('/info')
def info():
    """Get model information"""
    return jsonify({
        'model': 'Severity Classifier',
        'severity_mappings': predictor.mappings,
        'features': len(predictor.classifier.feature_names),
        'model_type': 'XGBoost',
        'timestamp': datetime.now().isoformat()
    })


if __name__ == '__main__':
    print("="*60)
    print("🚑 EMERGENCY SEVERITY PREDICTION API")
    print("="*60)
    print("\nStarting server...")
    print("API will be available at: http://localhost:5000")
    print("\nEndpoints:")
    print("  GET  /           - API info")
    print("  GET  /health     - Health check")
    print("  POST /predict    - Predict single call")
    print("  POST /batch_predict - Predict multiple calls")
    print("  GET  /info       - Model information")
    print("\n" + "="*60)
    
    # Run server
    app.run(host='0.0.0.0', port=5000, debug=True)
