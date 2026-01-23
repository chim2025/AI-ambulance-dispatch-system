import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from pathlib import Path
from faker import Faker
from geopy.distance import geodesic
import json
from roads import LAGOS_ROADS

np.random.seed(42)
random.seed(42)
faker = Faker()
Faker.seed(42)

CONFIG_PATH = Path(__file__).parent / "config" / "synthetic_data_config.json"
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)


BASE_DIR = Path(__file__).resolve().parents[1]
REAL_HOSPITAL_DATA_PATH = (
    BASE_DIR
    / "raw"
    / "hospital_data_cleaned.csv"
)
print("Resolved path:", REAL_HOSPITAL_DATA_PATH)
print("Exists:", REAL_HOSPITAL_DATA_PATH.exists())


def random_choice_weighted(options, weights=None):
    return np.random.choice(options, p=weights) if weights else random.choice(options)

def random_lat_lon(lat_range=(6.4, 6.6), lon_range=(3.3, 3.5)):
    return np.random.uniform(*lat_range), np.random.uniform(*lon_range)

def random_date(start_year=2023):
    start = datetime(start_year, 1, 1)
    return start + timedelta(
        days=random.randint(0, 364),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59)
    )

def get_severity_category_for_symptom(symptom, config=CONFIG):
    """Get the severity category for a symptom using medical standards"""
    for cat in config["severity_categories"]:
        if symptom in cat["symptoms"]:
            severity = random_choice_weighted(
                cat["severity_levels"], 
                weights=cat.get("weights")
            )
            return severity, cat
    return 2, {"criticality": "less_urgent", "name": "level_4_less_urgent"}

def classify_criticality(severity):
    """Map severity level to criticality using medical standards"""
    if severity >= 5:
        return "life_threatening"
    elif severity == 4:
        return "emergent"
    elif severity == 3:
        return "urgent"
    elif severity == 2:
        return "less_urgent"
    else:
        return "non_urgent"

def get_survival_rate(category_name, response_time_minutes, config=CONFIG):
    """Get medically accurate survival rate based on category and response time"""
    survival_data = config["survival_rates"].get(category_name, {})
    
    if response_time_minutes <= 5:
        key = "0-5_min"
    elif response_time_minutes <= 10:
        key = "5-10_min" if "5-10_min" in survival_data else "0-10_min"
    elif response_time_minutes <= 15:
        key = "10-15_min"
    elif response_time_minutes <= 20:
        key = "15-20_min" if "15-20_min" in survival_data else "10-20_min"
    elif response_time_minutes <= 30:
        key = "20-30_min"
    elif response_time_minutes <= 40:
        key = "30-40_min"
    elif response_time_minutes <= 60:
        key = "40-60_min" if "40-60_min" in survival_data else "40+_min"
    else:
        sorted_keys = sorted(survival_data.keys())
        key = sorted_keys[-1] if sorted_keys else "60+_min"
    
    base_rate = survival_data.get(key, 0.90)
    variance = np.random.uniform(-0.05, 0.05)
    survival_prob = np.clip(base_rate + variance, 0.0, 1.0)
    
    return survival_prob

def generate_transcript(symptom, caller_name, relationship, severity, config=CONFIG):
    """Generate medically accurate transcript based on symptom severity"""
    if severity >= 4:
        template_type = random.choices(["neutral", "mild_local"], weights=[0.3, 0.7])[0]
    else:
        template_type = random.choices(["neutral", "mild_local"], weights=[0.6, 0.4])[0]
    
    tmpl = config["transcript_templates"][template_type]
    
    symptom_desc = tmpl["symptoms"].get(
        symptom, 
        f"The patient is experiencing {symptom.replace('_', ' ')}."
    )
    
    intro = random.choice(tmpl['intros']).format(
        caller_name=caller_name, 
        relationship=relationship
    )
    
    condition = random.choice(tmpl['conditions'])
    location = random.choice(tmpl['locations'])
    urgency = random.choice(tmpl['urgency'])
    
    transcript = f"{intro} {symptom_desc} {condition} We are {location}. {urgency}"
    
    return transcript

def find_nearest_hospital(call_lat, call_lon, hospitals_df):
    """Find nearest hospital to call location"""
    min_distance = float('inf')
    nearest_hospital = None
    for _, row in hospitals_df.iterrows():
        dist = geodesic((call_lat, call_lon), (row['latitude'], row['longitude'])).km
        if dist < min_distance:
            min_distance = dist
            nearest_hospital = row['name']
    return nearest_hospital, round(min_distance, 2)

def get_dispatch_decision(category_info, criticality):
    """Determine if ambulance is dispatched based on medical protocols"""
    dispatch_prob = category_info.get("dispatch_probability", 0.7)
    
    if random.random() < dispatch_prob:
        return "dispatched"
    else:
        if criticality in ["life_threatening", "emergent"]:
            return "delayed"
        else:
            return random.choice(["delayed", "not_dispatched"])

def load_real_hospital_data():
    """
    Load REAL hospital data scraped from OpenStreetMap
    This replaces the synthetic hospital generation
    """
    try:
        df = pd.read_csv(REAL_HOSPITAL_DATA_PATH)
    
        if 'hospital_id' not in df.columns:
            df['hospital_id'] = [f'HOSP_{i:04d}' for i in range(len(df))]
        
        
        required_cols = ['hospital_id', 'name', 'latitude', 'longitude']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        print(f"Loaded {len(df)} REAL hospitals from cleaned data")
        print(f" - Trauma Level 1: {(df['trauma_level'] == 1).sum()}")
        print(f" - Trauma Level 2: {(df['trauma_level'] == 2).sum()}")
        print(f" - Trauma Level 3: {(df['trauma_level'] == 3).sum()}")
        
        return df
        
    except FileNotFoundError:
        print(f" ERROR: Could not find real hospital data at {REAL_HOSPITAL_DATA_PATH}")
        print("  Please run the hospital data cleaner first!")
        print("  Falling back to synthetic hospital data...")
        return generate_hospital_data_fallback()

def generate_hospital_data_fallback(num_hospitals=50):
    """
    Fallback: Generate synthetic hospital data if real data not available
    Only used if real data file is missing
    """
    hospitals = []
    for i in range(num_hospitals):
        lat, lon = random_lat_lon()
        hospitals.append({
            'hospital_id': f'HOSP_SYN_{i:02d}',
            'name': random_choice_weighted(CONFIG["hospital_names_nigeria"]),
            'city': 'Lagos',
            'address': faker.street_address(),
            'latitude': lat,
            'longitude': lon,
            'specialties': ','.join(CONFIG["hospital_specialties"][i % len(CONFIG["hospital_specialties"])]),
            'er_capacity': random.randint(20, 50),
            'trauma_level': random.choice([1, 2, 3])
        })
    return pd.DataFrame(hospitals)

def generate_traffic_data(num_records=100000):
    """Generate traffic data"""
    data = []
    num_segments = CONFIG.get("num_road_segments", 100)
    
    for segment_id in range(num_segments):
        road_name = random.choice(LAGOS_ROADS)
        road_type = random_choice_weighted(["Highway", "Street", "Avenue", "Boulevard", "Lane"])
        
        for _ in range(num_records // num_segments):
            timestamp = random_date()
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            
            if hour in CONFIG["traffic"]["rush_hours"]:
                avg_speed = np.random.normal(CONFIG["traffic"]["rush_mean"], CONFIG["traffic"]["rush_std"])
            elif hour in CONFIG["traffic"]["night_hours"]:
                avg_speed = np.random.normal(CONFIG["traffic"]["night_mean"], CONFIG["traffic"]["night_std"])
            else:
                avg_speed = np.random.normal(CONFIG["traffic"]["day_mean"], CONFIG["traffic"]["day_std"])
            
            if day_of_week >= 5:
                avg_speed *= CONFIG["traffic"]["weekend_speed_factor"]
            
            avg_speed = max(CONFIG["traffic"]["min_speed"], 
                          min(CONFIG["traffic"]["max_speed"], avg_speed))
            
            data.append({
                'segment_id': f'SEG_{segment_id:03d}',
                'road_name': f"{road_name} {road_type}",
                'timestamp': timestamp,
                'average_speed': avg_speed,
                'hour': hour,
                'day_of_week': day_of_week,
                'is_weekend': int(day_of_week >= 5)
            })
    
    df = pd.DataFrame(data)
    df.to_csv("data/raw/traffic_data.csv", index=False)
    print(f"Generated {num_records} traffic records")
    return df

def generate_emergency_calls(num_calls=100000, hospitals_df=None):
    """Generate medically accurate emergency call data using REAL hospitals"""
    data = []
    
    print(f"\nGenerating {num_calls} emergency calls...")
    print(f"Using {len(hospitals_df)} real hospitals for routing\n")
    
    for i in range(num_calls):
        if i % 1000 == 0 and i > 0:
            print(f"  Generated {i}/{num_calls} calls...")
        
        call_time = random_date()
        hour = call_time.hour
        
        symptom = random_choice_weighted(CONFIG["symptoms"])
        severity, category_info = get_severity_category_for_symptom(symptom)
        criticality = classify_criticality(severity)
        category_name = category_info.get("name", "level_4_less_urgent")
        
        lat, lon = random_lat_lon()
        location_type = random_choice_weighted(CONFIG["location_types"])
        
        caller_name = faker.name()
        relationship = random_choice_weighted(CONFIG["caller_relationships"])
        
        transcript = generate_transcript(symptom, caller_name, relationship, severity)
        
       
        nearest_hospital, distance_km = find_nearest_hospital(lat, lon, hospitals_df)
        if hour in CONFIG["traffic"]["rush_hours"]:
            avg_speed = np.random.uniform(20, 35)
        elif hour in CONFIG["traffic"]["night_hours"]:
            avg_speed = np.random.uniform(45, 55)
        else:
            avg_speed = np.random.uniform(30, 45)
        
        travel_time_min = (distance_km / avg_speed) * 60
        
        dispatch_status = get_dispatch_decision(category_info, criticality)
        
        if travel_time_min <= 10:
            response_label = "fast"
        elif travel_time_min <= 20:
            response_label = "medium"
        else:
            response_label = "slow"
        
        survival_prob = get_survival_rate(category_name, travel_time_min)
        
        if dispatch_status == "not_dispatched":
            survival_prob *= 0.5
        elif dispatch_status == "delayed":
            survival_prob *= 0.7
        
        survival_outcome = "survived" if random.random() < survival_prob else "fatal"
        
        if symptom in ["cardiac_arrest", "chest_pain_cardiac", "stroke_symptoms"]:
            age = int(np.clip(np.random.normal(65, 15), 30, 95))
        else:
            age = int(np.clip(np.random.normal(45, 25), 0, 100))
        
        data.append({
            'call_id': f'CALL_{i:06d}',
            'call_time': call_time,
            'caller_name': caller_name,
            'caller_relationship': relationship,
            'transcript': transcript,
            'symptom': symptom,
            'severity': severity,
            'criticality': criticality,
            'severity_category': category_name,
            'age': age,
            'location_type': location_type,
            'latitude': lat,
            'longitude': lon,
            'nearest_hospital': nearest_hospital,
            'distance_to_hospital_km': distance_km,
            'ambulance_travel_time_minutes': round(travel_time_min, 2),
            'dispatch_status': dispatch_status,
            'response_time_label': response_label,
            'survival_probability': round(survival_prob, 4),
            'survival_outcome': survival_outcome
        })
    
    df = pd.DataFrame(data)
    print(df['criticality'].value_counts())

    for crit in df['criticality'].unique():
        subset = df[df['criticality'] == crit]
        dispatch_rate = (subset['dispatch_status'] == 'dispatched').sum() / len(subset)
        print(f"  {crit}: {dispatch_rate:.2%}")
    
    for crit in df['criticality'].unique():
        subset = df[df['criticality'] == crit]
        survival_rate = (subset['survival_outcome'] == 'survived').sum() / len(subset)
        print(f"  {crit}: {survival_rate:.2%}")
    
    for crit in ['life_threatening', 'emergent']:
        if crit in df['criticality'].values:
            subset = df[df['criticality'] == crit]
            corr = subset['ambulance_travel_time_minutes'].corr(
                (subset['survival_outcome'] == 'survived').astype(int)
            )
            print(f"  {crit}: {corr:.3f} (should be negative)")
   
    hospital_counts = df['nearest_hospital'].value_counts().head(10)
    for hosp_id, count in hospital_counts.items():
        print(f"  {hosp_id}: {count} calls")
    
    df.to_csv("data/raw/emergency_calls.csv", index=False)
    print(f"\nGenerated {len(df)} emergency calls using REAL hospital data")
    
    return df

 
if __name__ == "__main__":
    hospitals_df = load_real_hospital_data()
    generate_traffic_data(num_records=100000)
    generate_emergency_calls(num_calls=50000, hospitals_df=hospitals_df)
    print("DATA GENERATION COMPLETE!")
   