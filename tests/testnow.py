# ============================================================
# FILE: testing/test_severity_model.py
# ============================================================
"""
Comprehensive model testing script
Tests the trained severity classifier on various scenarios
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import pandas as pd
import numpy as np
import json
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils.model_loader import load_severity_model

# Create output directory
OUTPUT_DIR = Path('testing/results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




def load_trained_model():
    """Load the trained model - now super simple!"""
   
    return load_severity_model()
def load_test_data():
    """Load test data (use held-out test set)"""
    print("\nLoading test data...")
    
   
    df = pd.read_csv('data/raw/emergency_calls.csv')
    
    from sklearn.model_selection import train_test_split
    
    X = df.drop('severity', axis=1)
    y = df['severity'].values
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    print(f" Loaded {len(X_test)} test samples")
    
    return X_test, y_test


def preprocess_for_prediction(X, feature_extractor, normalizer):
    """Preprocess data for prediction"""
    print("Scaler expects:", normalizer.n_features_in_)
    
    # Extract features
    X_features = feature_extractor.transform(X)
    
   
    numeric_cols = X_features.select_dtypes(include=['number']).columns
    X_numeric = X_features[numeric_cols]
    print("Test numeric columns:", X_numeric.columns.tolist())
    print("Number of test features:", X_numeric.shape[1])
    
    # Normalize (convert to numpy array to avoid feature name warning)
    X_normalized = normalizer.transform(X_numeric.values)

    
    return X_normalized


def evaluate_model(classifier, X_test, y_test, mappings):
    """Comprehensive model evaluation"""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Remap test labels to ML classes
    severity_mapping = {int(k): v for k, v in mappings['severity_mapping'].items()}
    y_test_ml = np.array([severity_mapping[val] for val in y_test])
    
    # Make predictions
    y_pred = classifier.predict(X_test)
    
    # Get medical severity predictions
    y_pred_medical = classifier.predict_medical_severity(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_ml, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test_ml, y_pred, average='weighted'
    )
    
    print(f"\n Overall Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    # Classification report
    print(f"\n Detailed Classification Report:")
    target_names = mappings['class_names']
    report = classification_report(y_test_ml, y_pred, target_names=target_names)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_test_ml, y_pred)
    print(f"\n Confusion Matrix:")
    print(cm)
    
    # Plot confusion matrix
    plot_confusion_matrix(cm, target_names)
    
    # Per-class analysis
    print(f"\n Per-Class Performance:")
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y_test_ml, y_pred)
    
    reverse_mapping = {int(k): int(v) for k, v in mappings['reverse_mapping'].items()}
    
    for i in range(len(target_names)):
        medical_severity = reverse_mapping[i]
        print(f"\n  Severity {medical_severity} (Class {i}):")
        print(f"    Precision: {precision_per_class[i]:.4f}")
        print(f"    Recall:    {recall_per_class[i]:.4f}")
        print(f"    F1-Score:  {f1_per_class[i]:.4f}")
        print(f"    Support:   {support_per_class[i]} samples")
    
    # Critical analysis for life-threatening cases
    life_threatening_class = len(target_names) - 1  # Highest severity
    lt_recall = recall_per_class[life_threatening_class]

    print(f"\n Critical Analysis:")
    print(f"  Life-threatening (Class {life_threatening_class}) Recall: {lt_recall:.4f}")
    if lt_recall < 0.85:
        print(f"    WARNING: Life-threatening recall is below 85%!")
        print(f"     This means {(1-lt_recall)*100:.1f}% of critical cases might be missed.")
    else:
        print(f"   Good! Most life-threatening cases are correctly identified.")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_medical': y_pred_medical
    }


def plot_confusion_matrix(cm, class_names):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Severity Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / 'confusion_matrix.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n Confusion matrix saved to: {output_path}")
    plt.close()


def test_edge_cases(classifier, feature_extractor, normalizer, mappings):
    """Test model on specific edge cases"""
    print("\n" + "="*60)
    print("EDGE CASE TESTING")
    print("="*60)
    
    
    test_cases = [
        {
            'name': 'Cardiac Arrest (Night, Elderly)',
            'data': {
                'transcript': 'Patient not breathing, no pulse, cardiac arrest!',
                'call_time': '2024-01-15 02:30:00',
                'caller_relationship': 'family',
                'location_type': 'residential',
                'latitude': 6.5244,
                'longitude': 3.3792,
                'age': 75
            },
            'expected_severity': 5
        },
        {
            'name': 'Minor Fracture (Daytime)',
            'data': {
                'transcript': 'Patient has broken wrist from a fall.',
                'call_time': '2024-01-15 14:30:00',
                'caller_relationship': 'self',
                'location_type': 'residential',
                'latitude': 6.4500,
                'longitude': 3.4000,
                'age': 35
            },
            'expected_severity': 2
        },
        {
            'name': 'Stroke Symptoms (Rush Hour)',
            'data': {
                'transcript': 'Face drooping, arm weakness, speech difficulty. Stroke!',
                'call_time': '2024-01-15 08:15:00',
                'caller_relationship': 'family',
                'location_type': 'residential',
                'latitude': 6.5000,
                'longitude': 3.3500,
                'age': 68
            },
            'expected_severity': 4
        },
        {
            'name': 'Chest Pain (Middle-aged)',
            'data': {
                'transcript': 'Severe chest pain radiating to left arm, breathing difficulty.',
                'call_time': '2024-01-15 18:00:00',
                'caller_relationship': 'bystander',
                'location_type': 'commercial',
                'latitude': 6.4400,
                'longitude': 3.4200,
                'age': 55
            },
            'expected_severity': 4
        }
    ]
    
    reverse_mapping = {int(k): int(v) for k, v in mappings['reverse_mapping'].items()}
    
    print("\nTesting edge cases...")
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. {test_case['name']}")
        print(f"   Expected: Severity {test_case['expected_severity']}")
        
        # Create DataFrame
        test_df = pd.DataFrame([test_case['data']])
        
        # Preprocess
        X_test = preprocess_for_prediction(test_df, feature_extractor, normalizer)
        
        # Predict
        result = classifier.predict_with_confidence(X_test)
        predicted_ml = result['predictions'][0]
        predicted_medical = result['medical_severity'][0]
        confidence = result['confidence'][0]
        
        print(f"   Predicted: Severity {predicted_medical} (confidence: {confidence:.2%})")
        
        # Check if correct
        is_correct = predicted_medical == test_case['expected_severity']
        status = " CORRECT" if is_correct else " INCORRECT"
        print(f"   {status}")
        
        results.append({
            'case': test_case['name'],
            'expected': test_case['expected_severity'],
            'predicted': predicted_medical,
            'confidence': confidence,
            'correct': is_correct
        })
    
    # Summary
    correct_count = sum(r['correct'] for r in results)
    total_count = len(results)
    
    print(f"\n Edge Case Results:")
    print(f"  Correct: {correct_count}/{total_count} ({correct_count/total_count*100:.1f}%)")
    
    return results


def test_confidence_calibration(classifier, X_test, y_test, mappings):
    """Test if model confidence is well-calibrated"""
    print("\n" + "="*60)
    print("CONFIDENCE CALIBRATION ANALYSIS")
    print("="*60)
    
    # Remap labels
    severity_mapping = {int(k): v for k, v in mappings['severity_mapping'].items()}
    y_test_ml = np.array([severity_mapping[val] for val in y_test])
    
    # Get predictions with confidence
    result = classifier.predict_with_confidence(X_test)
    predictions = result['predictions']
    confidences = result['confidence']
    
    # Bin by confidence
    bins = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    bin_labels = ['0-50%', '50-70%', '70-80%', '80-90%', '90-95%', '95-100%']
    
    print("\n Confidence Distribution:")
    print(f"  Mean confidence: {confidences.mean():.4f}")
    print(f"  Median confidence: {np.median(confidences):.4f}")
    print(f"  Min confidence: {confidences.min():.4f}")
    print(f"  Max confidence: {confidences.max():.4f}")
    
    print("\n Accuracy by Confidence Bin:")
    for i, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (confidences >= low) & (confidences < high)
        if mask.sum() > 0:
            bin_accuracy = (predictions[mask] == y_test_ml[mask]).mean()
            count = mask.sum()
            print(f"  {bin_labels[i]:10s}: {bin_accuracy:.4f} ({count:5d} samples)")
    
    # High confidence analysis
    high_conf_mask = confidences >= 0.90
    high_conf_accuracy = (predictions[high_conf_mask] == y_test_ml[high_conf_mask]).mean()
    
    print(f"\n High Confidence (≥90%) Analysis:")
    print(f"  Samples: {high_conf_mask.sum()} ({high_conf_mask.sum()/len(confidences)*100:.1f}%)")
    print(f"  Accuracy: {high_conf_accuracy:.4f}")
    
    if high_conf_accuracy > 0.95:
        print(f"Model is well-calibrated at high confidence!")
    else:
        print(f"Model may be overconfident. Consider calibration.")


def generate_test_report(results, mappings):
    """Generate comprehensive test report"""
    print("\n" + "="*60)
    print("GENERATING TEST REPORT")
    print("="*60)
    
    report = {
        'test_date': pd.Timestamp.now().isoformat(),
        'model_path': 'models/saved_models/severity_classifier.pkl',
        'test_samples': len(results['y_pred']),
        'metrics': {
            'accuracy': float(results['accuracy']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1_score': float(results['f1'])
        },
        'confusion_matrix': results['confusion_matrix'].tolist(),
        'severity_mappings': mappings
    }
    
    # Save report
    report_path = OUTPUT_DIR / 'test_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"Test report saved to: {report_path}")
    
    # Generate markdown report
    md_report = f"""# Severity Classifier Test Report

**Test Date:** {report['test_date']}  
**Model:** {report['model_path']}  
**Test Samples:** {report['test_samples']:,}

## Overall Performance

| Metric | Score |
|--------|-------|
| Accuracy | {results['accuracy']:.4f} |
| Precision | {results['precision']:.4f} |
| Recall | {results['recall']:.4f} |
| F1-Score | {results['f1']:.4f} |

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Severity Mapping
```json
{json.dumps(mappings['severity_mapping'], indent=2)}
```

## Recommendations

"""
    
   
    if results['accuracy'] >= 0.90:
        md_report += "-  **Excellent performance!** Model is ready for production.\n"
    elif results['accuracy'] >= 0.80:
        md_report += "-  **Good performance.** Consider minor improvements.\n"
    else:
        md_report += "- **Performance below expectations.** Recommend retraining with more data.\n"
    
    if results['recall'] < 0.85:
        md_report += "- **Low recall.** Model may miss critical cases. Investigate further.\n"
    
    md_path = OUTPUT_DIR / 'test_report.md'
    with open(md_path, 'w') as f:
        f.write(md_report)
    
    print(f"Markdown report saved to: {md_path}")


def main():
    """Main testing pipeline"""
    print("="*60)
    print("SEVERITY CLASSIFIER - COMPREHENSIVE TESTING")
    print("="*60)
    
   
    classifier, normalizer, feature_extractor, mappings = load_trained_model()
    
   
    X_test, y_test = load_test_data()
    
  
    print("\nPreprocessing test data...")
    X_test_processed = preprocess_for_prediction(X_test, feature_extractor, normalizer)
    

    results = evaluate_model(classifier, X_test_processed, y_test, mappings)

    edge_results = test_edge_cases(classifier, feature_extractor, normalizer, mappings)
    

    test_confidence_calibration(classifier, X_test_processed, y_test, mappings)
    
 
    generate_test_report(results, mappings)
    
    print("\n" + "="*60)
    print("TESTING COMPLETE!")
    print("="*60)
    print(f"\nResults saved in: {OUTPUT_DIR}/")
    print(f"  - confusion_matrix.png")
    print(f"  - test_report.json")
    print(f"  - test_report.md")
    print("="*60)


if __name__ == '__main__':
    main()