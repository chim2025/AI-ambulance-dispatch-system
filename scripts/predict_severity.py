
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import pandas as pd
import numpy as np
import json
from datetime import datetime
import argparse


class SeverityPredictor:
    """Wrapper for severity prediction"""
    
    def __init__(self, model_dir='models/saved_models'):
        self.model_dir = Path(model_dir)
        self.classifier = None
        self.normalizer = None
        self.feature_extractor = None
        self.mappings = None
        self.loaded = False
    
    def load_model(self):
        """Load trained model and artifacts"""
        if self.loaded:
            return
        
        print("Loading model...")
        
    
        with open(self.model_dir / 'severity_classifier.pkl', 'rb') as f:
            self.classifier = pickle.load(f)
        
       
        with open(self.model_dir / 'severity_normalizer.pkl', 'rb') as f:
            self.normalizer = pickle.load(f)
        
        
        with open(self.model_dir / 'feature_extractor.pkl', 'rb') as f:
            self.feature_extractor = pickle.load(f)
        
       
        with open(self.model_dir / 'severity_mappings.json', 'r') as f:
            self.mappings = json.load(f)
        
        self.loaded = True
        print("* Model loaded successfully!")
    
    def preprocess(self, data):
        """Preprocess input data"""
        if not self.loaded:
            self.load_model()
        
       
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = data.copy()
        
       
        df_features = self.feature_extractor.transform(df)
        
       
        numeric_cols = df_features.select_dtypes(include=['number']).columns
        df_numeric = df_features[numeric_cols]
        
      
        X_normalized = self.normalizer.transform(df_numeric)
        
        return X_normalized
    
    def predict(self, data, return_confidence=True):
       
        if not self.loaded:
            self.load_model()
        
      
        X = self.preprocess(data)
        
      
        if return_confidence:
            results = self.classifier.predict_with_confidence(X)
            
            return {
                'medical_severity': results['medical_severity'].tolist(),
                'confidence': results['confidence'].tolist(),
                'probabilities': results['probabilities'].tolist(),
                'ml_class': results['predictions'].tolist()
            }
        else:
            predictions = self.classifier.predict_medical_severity(X)
            return {'medical_severity': predictions.tolist()}
    
    def predict_single(self, call_data):
        """Predict severity for a single call"""
        result = self.predict(call_data, return_confidence=True)
        
        return {
            'medical_severity': result['medical_severity'][0],
            'confidence': result['confidence'][0],
            'probabilities': result['probabilities'][0],
            'ml_class': result['ml_class'][0]
        }
    
    def get_severity_label(self, severity_value):
        """Convert severity value to human-readable label"""
        labels = {
            2: 'Less Urgent',
            3: 'Urgent',
            4: 'Emergent',
            5: 'Life-Threatening'
        }
        return labels.get(severity_value, 'Unknown')
    
    def get_dispatch_recommendation(self, severity_value):
        """Get dispatch recommendation based on severity"""
        recommendations = {
            5: {
                'priority': 'IMMEDIATE',
                'response_time': '0-5 minutes',
                'ambulance': 'YES - IMMEDIATE DISPATCH',
                'notes': 'Life-threatening emergency. Dispatch immediately.'
            },
            4: {
                'priority': 'HIGH',
                'response_time': '5-10 minutes',
                'ambulance': 'YES - HIGH PRIORITY',
                'notes': 'Emergent situation. Quick response needed.'
            },
            3: {
                'priority': 'MEDIUM',
                'response_time': '10-30 minutes',
                'ambulance': 'YES - NORMAL PRIORITY',
                'notes': 'Urgent but stable. Standard dispatch.'
            },
            2: {
                'priority': 'LOW',
                'response_time': '30-60 minutes',
                'ambulance': 'OPTIONAL',
                'notes': 'Less urgent. Evaluate if ambulance needed.'
            }
        }
        return recommendations.get(severity_value, recommendations[2])


def predict_from_csv(csv_path, output_path=None):
    """Predict severity for calls in a CSV file"""
    print(f"\n Processing CSV: {csv_path}")
    
   
    df = pd.read_csv(csv_path)
    print(f"   Found {len(df)} calls")
    
  
    predictor = SeverityPredictor()
    predictor.load_model()
    
    
    print("   Making predictions...")
    results = predictor.predict(df, return_confidence=True)
    
    
    df['predicted_severity'] = results['medical_severity']
    df['prediction_confidence'] = results['confidence']
    df['severity_label'] = df['predicted_severity'].apply(
        predictor.get_severity_label
    )
    
    
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"* Results saved to: {output_path}")
    
  
    print(f"\n Prediction Summary:")
    print(df['severity_label'].value_counts().to_string())
    print(f"\n   Average confidence: {df['prediction_confidence'].mean():.2%}")
    
    return df


def predict_single_call(call_data):
    """Predict severity for a single call"""
    print("\n Emergency Call Prediction")
    print("="*60)
    
    
    predictor = SeverityPredictor()
    predictor.load_model()
    
    
    result = predictor.predict_single(call_data)
    
    severity = result['medical_severity']
    confidence = result['confidence']
    
    
    severity_label = predictor.get_severity_label(severity)
    dispatch_rec = predictor.get_dispatch_recommendation(severity)
    
   
    print(f"\n Call Details:")
    for key, value in call_data.items():
        print(f"   {key}: {value}")
    
    print(f"\n Prediction:")
    print(f"   Medical Severity: {severity} ({severity_label})")
    print(f"   Confidence: {confidence:.2%}")
    print(f"   ML Class: {result['ml_class']}")
    
    print(f"\n Dispatch Recommendation:")
    print(f"   Priority: {dispatch_rec['priority']}")
    print(f"   Response Time: {dispatch_rec['response_time']}")
    print(f"   Ambulance: {dispatch_rec['ambulance']}")
    print(f"   Notes: {dispatch_rec['notes']}")
    
    print(f"\nProbability Distribution:")
    probs = result['probabilities']
    for i, prob in enumerate(probs):
        reverse_mapping = {int(k): int(v) for k, v in predictor.mappings['reverse_mapping'].items()}
        medical_sev = reverse_mapping[i]
        label = predictor.get_severity_label(medical_sev)
        bar = '*' * int(prob * 50)
        print(f"   Severity {medical_sev} ({label:17s}): {prob:6.2%} {bar}")
    
    print("="*60)
    
    return result


def predict_interactive():
    """Interactive prediction mode"""
    print("\n INTERACTIVE SEVERITY PREDICTION")
    print("="*60)
    print("Enter emergency call details (or 'quit' to exit)")
    print("="*60)
    
    predictor = SeverityPredictor()
    predictor.load_model()
    
    while True:
        print("\n" + "-"*60)
        
       
        transcript = input("\n Call transcript: ").strip()
        if transcript.lower() in ['quit', 'exit', 'q']:
            break
        
        call_time = input(" Call time (YYYY-MM-DD HH:MM:SS) [default: now]: ").strip()
        if not call_time:
            call_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        relationship = input(" Caller relationship [self/family/friend/bystander/healthcare_worker]: ").strip()
        if not relationship:
            relationship = 'self'
        
        location_type = input(" Location type [residential/commercial/street/public_facility/industrial]: ").strip()
        if not location_type:
            location_type = 'residential'
        
        age = input(" Patient age [default: 50]: ").strip()
        age = int(age) if age else 50
        
       
        call_data = {
            'transcript': transcript,
            'call_time': call_time,
            'caller_relationship': relationship,
            'location_type': location_type,
            'latitude': 6.5244, 
            'longitude': 3.3792,
            'age': age
        }
        
        
        result = predict_single_call(call_data)
        
       
        continue_pred = input("\n\nMake another prediction? (y/n): ").strip().lower()
        if continue_pred != 'y':
            break
    
    print("\n Goodbye!")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Predict emergency call severity',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python scripts/predict_severity.py --interactive

  # Predict from CSV
  python scripts/predict_severity.py --csv data/new_calls.csv --output results.csv

  # Single call prediction
  python scripts/predict_severity.py --single \\
    --transcript "Patient not breathing, cardiac arrest!" \\
    --time "2024-01-15 02:30:00" \\
    --relationship family \\
    --location residential \\
    --age 75
        """
    )
    
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Interactive prediction mode')
    parser.add_argument('--csv', type=str,
                       help='CSV file with calls to predict')
    parser.add_argument('--output', '-o', type=str,
                       help='Output CSV file for predictions')
    parser.add_argument('--single', '-s', action='store_true',
                       help='Single call prediction mode')
    parser.add_argument('--transcript', type=str,
                       help='Call transcript text')
    parser.add_argument('--time', type=str,
                       help='Call time (YYYY-MM-DD HH:MM:SS)')
    parser.add_argument('--relationship', type=str, default='self',
                       help='Caller relationship')
    parser.add_argument('--location', type=str, default='residential',
                       help='Location type')
    parser.add_argument('--age', type=int, default=50,
                       help='Patient age')
    
    args = parser.parse_args()
    
    if args.interactive:
        predict_interactive()
    
    elif args.csv:
        predict_from_csv(args.csv, args.output)
    
    elif args.single:
        if not args.transcript:
            print("Error: --transcript required for single prediction")
            return
        
        call_data = {
            'transcript': args.transcript,
            'call_time': args.time or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'caller_relationship': args.relationship,
            'location_type': args.location,
            'latitude': 6.5244,
            'longitude': 3.3792,
            'age': args.age
        }
        
        predict_single_call(call_data)
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
