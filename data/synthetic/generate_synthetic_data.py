# ============================================================
# FILE: data/synthetic/generate_synthetic_data.py
# ============================================================

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)


def generate_emergency_calls(num_calls=10000):
    """Generate synthetic emergency call data"""
    
    data = []
    start_date = datetime(2023, 1, 1)
    
    symptoms = [
        'chest pain', 'difficulty breathing', 'unconscious', 'severe bleeding',
        'broken bone', 'stroke symptoms', 'allergic reaction', 'cardiac arrest',
        'seizure', 'fall injury', 'abdominal pain', 'head injury'
    ]
    
    location_types = ['residential', 'commercial', 'street', 'public_facility', 'industrial']
    caller_relationships = ['self', 'family', 'friend', 'bystander', 'healthcare_worker']
    
    for i in range(num_calls):
        # Time distribution (more calls during day, fewer at night)
        hour = int(np.random.normal(14, 6) % 24)
        call_time = start_date + timedelta(
            days=random.randint(0, 365),
            hours=hour,
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59)
        )
        
        # Severity based on symptoms and time
        symptom = random.choice(symptoms)
        
        if symptom in ['cardiac arrest', 'unconscious', 'stroke symptoms']:
            severity = random.choice([2, 3], p=[0.3, 0.7])
        elif symptom in ['chest pain', 'difficulty breathing', 'severe bleeding']:
            severity = random.choice([1, 2, 3], p=[0.2, 0.5, 0.3])
        else:
            severity = random.choice([0, 1, 2], p=[0.4, 0.5, 0.1])
        
        # Generate transcript
        transcript_templates = [
            f"Patient experiencing {symptom}, needs immediate help",
            f"Emergency! Someone has {symptom}",
            f"We need an ambulance, {symptom} situation",
            f"Please hurry, {symptom} at our location"
        ]
        
        data.append({
            'call_id': f'CALL_{i:06d}',
            'call_time': call_time,
            'transcript': random.choice(transcript_templates),
            'symptom': symptom,
            'severity': severity,
            'age': int(np.random.normal(50, 20)),
            'location_type': random.choice(location_types),
            'caller_relationship': random.choice(caller_relationships),
            'latitude': np.random.uniform(6.4, 6.6),
            'longitude': np.random.uniform(3.3, 3.5)
        })
    
    df = pd.DataFrame(data)
    df.to_csv('data/raw/emergency_calls.csv', index=False)
    print(f"Generated {num_calls} emergency calls")
    return df


def generate_traffic_data(num_records=50000):
    """Generate synthetic traffic data"""
    
    data = []
    start_date = datetime(2023, 1, 1)
    
    # 100 road segments
    for segment_id in range(100):
        for i in range(num_records // 100):
            timestamp = start_date + timedelta(
                days=random.randint(0, 365),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
            
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            
            # Traffic patterns
            if hour in [7, 8, 9, 17, 18, 19]:  # Rush hours
                avg_speed = np.random.normal(25, 10)
                congestion = np.random.uniform(0.6, 0.9)
            elif 0 <= hour <= 5:  # Night
                avg_speed = np.random.normal(50, 5)
                congestion = np.random.uniform(0.1, 0.3)
            else:  # Regular hours
                avg_speed = np.random.normal(40, 8)
                congestion = np.random.uniform(0.3, 0.6)
            
            # Weekend adjustment
            if day_of_week >= 5:
                avg_speed *= 1.2
                congestion *= 0.7
            
            avg_speed = max(10, min(60, avg_speed))
            
            data.append({
                'segment_id': f'SEG_{segment_id:03d}',
                'timestamp': timestamp,
                'average_speed': avg_speed,
                'congestion_level': congestion,
                'travel_time': 1000 / avg_speed * 3.6,  # seconds
                'hour': hour,
                'day_of_week': day_of_week,
                'is_weekend': int(day_of_week >= 5)
            })
    
    df = pd.DataFrame(data)
    df.to_csv('data/raw/traffic_data.csv', index=False)
    print(f"Generated {num_records} traffic records")
    return df


def generate_hospital_data():
    """Generate synthetic hospital data"""
    
    hospitals = []
    specialties_list = [
        ['general', 'trauma'],
        ['general', 'cardiac'],
        ['general', 'trauma', 'cardiac', 'stroke'],
        ['general', 'stroke'],
        ['general', 'trauma', 'cardiac']
    ]
    
    for i in range(5):
        hospitals.append({
            'hospital_id': f'HOSP_{i:02d}',
            'name': f'General Hospital {i+1}',
            'latitude': np.random.uniform(6.4, 6.6),
            'longitude': np.random.uniform(3.3, 3.5),
            'specialties': ','.join(specialties_list[i]),
            'er_capacity': random.randint(20, 50),
            'trauma_level': random.choice([1, 2, 3])
        })
    
    df = pd.DataFrame(hospitals)
    df.to_csv('data/raw/hospital_data.csv', index=False)
    print(f"Generated {len(hospitals)} hospital records")
    return df


if __name__ == '__main__':
    print("Generating synthetic data...")
    generate_emergency_calls(10000)
    generate_traffic_data(50000)
    generate_hospital_data()
    print("Data generation complete!")