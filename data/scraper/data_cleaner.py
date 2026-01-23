
import pandas as pd
import numpy as np
from pathlib import Path
from faker import Faker
import re

faker = Faker()
Faker.seed(42)

 
INPUT_FILE = "data/raw/hospital_data_real.csv"
OUTPUT_FILE = "data/raw/hospital_data_cleaned.csv"

NIGERIAN_AREAS = [
    'Ikeja', 'Lekki', 'Victoria Island', 'Ikoyi', 'Surulere', 'Yaba', 
    'Mushin', 'Oshodi', 'Alimosho', 'Badagry', 'Epe', 'Ikorodu',
    'Apapa', 'Lagos Island', 'Agege', 'Ifako-Ijaiye', 'Kosofe', 'Ojo'
]

HOSPITAL_TYPES = [
    'General Hospital',
    'Medical Centre',
    'Community Health Centre',
    'Specialist Hospital',
    'Clinic and Maternity',
    'Wellness Centre',
    'Medical Center',
    'Healthcare Facility'
]



def load_hospital_data(filepath):
    """Load the scraped hospital data"""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} hospitals from {filepath}")
    return df

def identify_unknown_hospitals(df):
    """Identify hospitals with unknown or generic names"""
    unknown_mask = (
        df['name'].str.lower().str.contains('unknown', na=False) |
        (df['name'] == 'Hospital') |
        (df['name'] == 'Clinic') |
        (df['name'].isna())
    )
    
    unknown_count = unknown_mask.sum()
    print(f"\nFound {unknown_count} hospitals with unknown/generic names ({unknown_count/len(df)*100:.1f}%)")
    
    return unknown_mask

def generate_realistic_hospital_name(row):
    """
    Generate a realistic hospital name based on location
    Uses nearby area or coordinates to create plausible name
    """
    lat, lon = row['latitude'], row['longitude']
    
  
    if pd.notna(row.get('city')) and row['city'] != 'Lagos':
        area = row['city']
    elif pd.notna(row.get('address')) and len(str(row['address'])) > 0:
       
        address = str(row['address'])
        for nigerian_area in NIGERIAN_AREAS:
            if nigerian_area.lower() in address.lower():
                area = nigerian_area
                break
        else:
            area = np.random.choice(NIGERIAN_AREAS)
    else:
       
        if lon < 3.35:
            area = np.random.choice(['Badagry', 'Ojo', 'Amuwo-Odofin'])
        elif lon < 3.40:
            area = np.random.choice(['Ikeja', 'Agege', 'Alimosho', 'Ifako-Ijaiye'])
        elif lat > 6.55:
            area = np.random.choice(['Mushin', 'Surulere', 'Yaba'])
        elif lat < 6.45:
            area = np.random.choice(['Ikorodu', 'Kosofe', 'Epe'])
        else:
            area = np.random.choice(['Victoria Island', 'Ikoyi', 'Lagos Island', 'Lekki'])
    
   
    hospital_type = np.random.choice(HOSPITAL_TYPES)
    
  
    if np.random.random() < 0.7:
        name = f"{area} {hospital_type}"
    else:
      
        prefix = np.random.choice(['St.', 'Divine', 'Trinity', 'Grace', 'Hope', 
                                   'Mercy', 'Faith', 'Royal', 'Premier', 'Excel'])
        name = f"{prefix} {hospital_type}"
    
    return name

def improve_trauma_levels(df):
    """
    Improve trauma level assignments based on hospital characteristics
    """
    def assign_trauma_level(row):
        name = str(row['name']).lower()
        
       
        if any(word in name for word in ['teaching', 'university', 'luth', 'uch']):
            return 1
        
      
        elif any(word in name for word in ['general', 'federal', 'state', 'national']):
            return 2
        
      
        elif 'medical centre' in name or 'medical center' in name:
            
            if pd.notna(row.get('er_capacity')) and row['er_capacity'] > 30:
                return 2
            else:
                return 3
        
        
        else:
            return 3
    
    df['trauma_level'] = df.apply(assign_trauma_level, axis=1)
    return df

def enhance_missing_data(df):
    """Fill in other missing data fields"""
    
   
    if 'emergency' in df.columns:
        df['emergency'] = df['emergency'].fillna('yes')
    
 
    if 'city' in df.columns:
        df['city'] = df['city'].fillna('Lagos')
    
  
    if 'specialties' in df.columns:
        df['specialties'] = df['specialties'].fillna('general,emergency')
    
    return df

def calculate_data_quality_score(row):
    """
    Calculate quality score for each hospital (0-100)
    Based on completeness of information
    """
    score = 0
    
   
    if pd.notna(row['name']) and 'unknown' not in str(row['name']).lower():
        score += 20
   
    if pd.notna(row['latitude']) and pd.notna(row['longitude']):
        score += 20
    
  
    if pd.notna(row.get('address')) and len(str(row['address'])) > 10:
        score += 15
    
  
    if pd.notna(row.get('phone')) and len(str(row['phone'])) > 5:
        score += 15
    
   
    if row.get('emergency') == 'yes':
        score += 10
  
    if row.get('trauma_level') in [1, 2]:
        score += 10
    
   
    if pd.notna(row.get('er_capacity')) and row['er_capacity'] > 0:
        score += 10
    
    return score

def clean_and_enhance_hospitals(df, strategy='hybrid'):
    """
    Main cleaning function
    
    Strategies:
    - 'remove': Remove all unknown hospitals
    - 'rename': Generate realistic names for unknown hospitals
    - 'hybrid': Keep good unknowns, remove poor quality ones
    """
    print("\n" + "="*60)
    print("CLEANING HOSPITAL DATA")
    print("="*60)
    
    original_count = len(df)
    
 
    unknown_mask = identify_unknown_hospitals(df)
    
    if strategy == 'remove':
      
        df = df[~unknown_mask].copy()
        print(f"\nStrategy: REMOVE - Removed {original_count - len(df)} unknown hospitals")
    
    elif strategy == 'rename':
      
        print(f"\nStrategy: RENAME - Generating names for {unknown_mask.sum()} hospitals")
        df.loc[unknown_mask, 'name'] = df[unknown_mask].apply(
            generate_realistic_hospital_name, axis=1
        )
    
    elif strategy == 'hybrid':
       
        df['quality_score'] = df.apply(calculate_data_quality_score, axis=1)
        
      
        
        unknown_good = unknown_mask & (df['quality_score'] >= 40)
        unknown_poor = unknown_mask & (df['quality_score'] < 40)
        
        print(f"\nStrategy: HYBRID")
        print(f"  - Unknown hospitals with good data: {unknown_good.sum()} (will rename)")
        print(f"  - Unknown hospitals with poor data: {unknown_poor.sum()} (will remove)")
        
      
        df.loc[unknown_good, 'name'] = df[unknown_good].apply(
            generate_realistic_hospital_name, axis=1
        )
        
      
        df = df[~unknown_poor].copy()
    
  
    df = improve_trauma_levels(df)
    
  
    df = enhance_missing_data(df)
    
   
    df['quality_score'] = df.apply(calculate_data_quality_score, axis=1)
    
    print(f"\nFinal count: {len(df)} hospitals (removed {original_count - len(df)})")
    
    return df

def validate_cleaned_data(df):
    """Validate the cleaned data"""
    print("\n" + "="*60)
    print("CLEANED DATA VALIDATION")
    print("="*60)
    
    print(f"\nTotal hospitals: {len(df)}")
    
    
    unknown_count = df['name'].str.lower().str.contains('unknown', na=False).sum()
    print(f"\nName Quality:")
    print(f"  - Hospitals with 'Unknown' in name: {unknown_count}")
    print(f"  - Hospitals with proper names: {len(df) - unknown_count}")
    
    
    print(f"\nTrauma Level Distribution:")
    print(df['trauma_level'].value_counts().sort_index())
    
  
    print(f"\nQuality Score Distribution:")
    print(f"  - Excellent (80-100): {(df['quality_score'] >= 80).sum()}")
    print(f"  - Good (60-79): {((df['quality_score'] >= 60) & (df['quality_score'] < 80)).sum()}")
    print(f"  - Fair (40-59): {((df['quality_score'] >= 40) & (df['quality_score'] < 60)).sum()}")
    print(f"  - Poor (<40): {(df['quality_score'] < 40).sum()}")
    print(f"  - Average quality: {df['quality_score'].mean():.1f}/100")
    
   
    print(f"\nGeographic Coverage:")
    print(f"  - Latitude range: {df['latitude'].min():.4f} to {df['latitude'].max():.4f}")
    print(f"  - Longitude range: {df['longitude'].min():.4f} to {df['longitude'].max():.4f}")
    
 
    if 'emergency' in df.columns:
        emergency_count = (df['emergency'] == 'yes').sum()
        print(f"\nEmergency Services:")
        print(f"  - Hospitals with ER: {emergency_count} ({emergency_count/len(df)*100:.1f}%)")
    
   
    print(f"\nSample of Top 10 Hospitals (by quality):")
    top_hospitals = df.nlargest(10, 'quality_score')[['name', 'trauma_level', 'quality_score', 'city']]
    print(top_hospitals.to_string(index=False))
    
    print("\n" + "="*60)

def save_cleaned_data(df, output_path):
    """Save the cleaned hospital data"""
  
    df_save = df.drop(columns=['quality_score'], errors='ignore')
    
    df_save.to_csv(output_path, index=False)
    print(f"\n Saved cleaned data to: {output_path}")
    
    # Also save JSON
    json_path = output_path.replace('.csv', '.json')
    df_save.to_json(json_path, orient='records', indent=2)
    print(f" Also saved as JSON: {json_path}")
    
    return df_save


def main():
    print("="*60)
    print("HOSPITAL DATA CLEANER")
    print("="*60)
    
   
    df = load_hospital_data(INPUT_FILE)
    
  
    print(f"\nInitial statistics:")
    print(f"  - Total hospitals: {len(df)}")
    if 'name' in df.columns:
        unknown_count = df['name'].str.lower().str.contains('unknown', na=False).sum()
        print(f"  - Unknown hospitals: {unknown_count} ({unknown_count/len(df)*100:.1f}%)")
    if 'trauma_level' in df.columns:
        print(f"  - Trauma level 3: {(df['trauma_level'] == 3).sum()}")
    
 
    print("\n" + "="*60)
    print("CHOOSE CLEANING STRATEGY:")
    print("="*60)
    print("1. REMOVE: Delete all 'Unknown Hospital' entries (most conservative)")
    print("2. RENAME: Generate realistic names for unknowns (keep all data)")
    print("3. HYBRID: Keep good unknowns with realistic names, remove poor quality ones (RECOMMENDED)")
    print("\nUsing: HYBRID (recommended)")
    print("="*60)
    
    df_cleaned = clean_and_enhance_hospitals(df, strategy='hybrid')
    

    validate_cleaned_data(df_cleaned)
    

    save_cleaned_data(df_cleaned, OUTPUT_FILE)
    
    print("\n" + "="*60)
    print("CLEANING COMPLETE!")
    print("="*60)
    print("\nYou now have clean hospital data ready to use!")
    print(f"File: {OUTPUT_FILE}")
    print(f"\nNext: Update your generate_synthetic_data.py to use this file")
    print("="*60)

if __name__ == "__main__":
    main()
