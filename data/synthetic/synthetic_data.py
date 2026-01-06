# FILE: data/synthetic/generate_synthetic_data.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from pathlib import Path
from faker import Faker
from geopy.distance import geodesic
import json

# -----------------------------
# Setup
# -----------------------------
np.random.seed(42)
random.seed(42)
faker = Faker()
Faker.seed(42)

CONFIG_PATH = Path(__file__).parent / "config" / "synthetic_data_config.json"
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

# -----------------------------
# Helper Functions
# -----------------------------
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

def get_severity_for_symptom(symptom, config=CONFIG):
    for cat in config["severity_categories"]:
        if symptom in cat["symptoms"]:
            return random_choice_weighted(cat["severity_levels"], weights=cat.get("weights"))
    return random.randint(0, 2)

def classify_criticality(severity):
    if severity >= 2:
        return "life_threatening"
    elif severity == 1:
        return "urgent"
    return "non_urgent"

def generate_transcript(symptom, caller_name=None, relationship=None, severity=None, config=CONFIG):
    if caller_name is None:
        caller_name = faker.name()
    if relationship is None:
        relationship = random_choice_weighted(CONFIG["caller_relationships"])

    if severity is None:
        severity = get_severity_for_symptom(symptom)

    # Tone weights based on severity
    if severity >= 2:
        weights = [0.2, 0.4, 0.4]  # life-threatening
    elif severity == 1:
        weights = [0.4, 0.5, 0.1]  # urgent
    else:
        weights = [0.8, 0.2, 0.0]  # non-urgent

    tone = random_choice_weighted(["neutral", "mild_local", "strong_local"], weights)
    tmpl = config["transcript_templates"][tone]

    return (
        f"{random.choice(tmpl['intros']).format(caller_name=caller_name, relationship=relationship)} "
        f"{random.choice(tmpl['symptoms']).format(symptom=symptom, relationship=relationship)} "
        f"{random.choice(tmpl['conditions'])} "
        f"{random.choice(tmpl['locations'])}. "
        f"{random.choice(tmpl['urgency'])}"
    )

def find_nearest_hospital(call_lat, call_lon, hospitals_df):
    min_distance = float('inf')
    nearest_hospital = None
    for _, row in hospitals_df.iterrows():
        dist = geodesic((call_lat, call_lon), (row['latitude'], row['longitude'])).km
        if dist < min_distance:
            min_distance = dist
            nearest_hospital = row['hospital_id']
    return nearest_hospital, round(min_distance, 2)

# -----------------------------
# Data Generators
# -----------------------------
def generate_hospital_data(num_hospitals=5):
    hospitals = []
    for i in range(num_hospitals):
        lat, lon = random_lat_lon()
        hospitals.append({
            'hospital_id': f'HOSP_{i:02d}',
            'name': random_choice_weighted(CONFIG["hospital_names_nigeria"]) + " Hospital",
            'city': faker.city(),
            'address': faker.street_address(),
            'latitude': lat,
            'longitude': lon,
            'specialties': ','.join(CONFIG["hospital_specialties"][i % len(CONFIG["hospital_specialties"])]),
            'er_capacity': random.randint(20, 50),
            'trauma_level': random.choice([1, 2, 3])
        })
    df = pd.DataFrame(hospitals)
    df.to_csv("data/raw/hospital_data.csv", index=False)
    print(f"Generated {len(hospitals)} hospitals")
    return df

def generate_traffic_data(num_records=50000):
    data = []
    num_segments = CONFIG.get("num_road_segments", 100)
    for segment_id in range(num_segments):
        road_name = faker.street_name()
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
            avg_speed = max(CONFIG["traffic"]["min_speed"], min(CONFIG["traffic"]["max_speed"], avg_speed))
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

def generate_emergency_calls(num_calls=10000, hospitals_df=None):
    data = []
    for i in range(num_calls):
        call_time = random_date()
        hour = call_time.hour
        symptom = random_choice_weighted(CONFIG["symptoms"])
        severity = get_severity_for_symptom(symptom)
        criticality = classify_criticality(severity)
        lat, lon = random_lat_lon()
        if hour in CONFIG["traffic"]["night_hours"] and random.random() < 0.6:
            continue
        caller_name = faker.name()
        relationship = random_choice_weighted(CONFIG["caller_relationships"])
        transcript = generate_transcript(symptom, caller_name, relationship, severity)

        # Nearest hospital
        nearest_hospital, distance_km = find_nearest_hospital(lat, lon, hospitals_df)

        # Ambulance travel time simulation (km/h)
        avg_speed = random.uniform(30, 60)
        travel_time_min = distance_km / avg_speed * 60

        # Dispatch status
        if criticality == "life_threatening":
            dispatch_status = random.choices(["dispatched","delayed"], weights=[0.8,0.2])[0]
        else:
            dispatch_status = random.choices(["dispatched","delayed","not_dispatched"], weights=[0.5,0.3,0.2])[0]

        # Response time label
        if travel_time_min <= 10:
            response_label = "fast"
        elif travel_time_min <= 20:
            response_label = "medium"
        else:
            response_label = "slow"

        # Survival outcome
        if criticality == "life_threatening":
            survival_prob = {"fast":0.9,"medium":0.6,"slow":0.3}[response_label]
        else:
            survival_prob = {"fast":0.99,"medium":0.95,"slow":0.9}[response_label]
        survival_outcome = "survived" if random.random() < survival_prob else "fatal"

        age = int(np.clip(np.random.normal(50, 20), 0, 100))
        location_type = random_choice_weighted(CONFIG["location_types"])

        data.append({
            'call_id': f'CALL_{i:06d}',
            'call_time': call_time,
            'caller_name': caller_name,
            'caller_relationship': relationship,
            'transcript': transcript,
            'symptom': symptom,
            'severity': severity,
            'criticality': criticality,
            'age': age,
            'location_type': location_type,
            'latitude': lat,
            'longitude': lon,
            'nearest_hospital': nearest_hospital,
            'distance_to_hospital_km': distance_km,
            'ambulance_travel_time_minutes': round(travel_time_min,2),
            'dispatch_status': dispatch_status,
            'response_time_label': response_label,
            'survival_outcome': survival_outcome
        })

    df = pd.DataFrame(data)
    df.to_csv("data/raw/emergency_calls.csv", index=False)
    print(f"Generated {len(df)} emergency calls with hospital proximity and dispatch info")
    return df

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    print("Generating synthetic dataset...")
    hospitals_df = generate_hospital_data(num_hospitals=5)
    generate_traffic_data(num_records=50000)
    generate_emergency_calls(num_calls=10000, hospitals_df=hospitals_df)
    print("Data generation complete!")
