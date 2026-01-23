
import requests
import pandas as pd
import time
from pathlib import Path
import json

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


LAGOS_BBOX = {
    "south": 6.3,
    "west": 3.0,
    "north": 6.8,
    "east": 3.7
}


def scrape_osm_hospitals_lagos():
    """
    Scrape real hospital data from OpenStreetMap for Lagos, Nigeria
    Returns DataFrame with hospital information
    Automatically splits Lagos into smaller bounding boxes to avoid timeouts
    """
    print("Fetching real hospital data from OpenStreetMap in chunks...")
    print("This may take a few minutes depending on server response...\n")
    
   
    overpass_url = "https://overpass.kumi.systems/api/interpreter"
    
   
    chunks = [
        {"south":6.3, "west":3.0, "north":6.55, "east":3.35},
        {"south":6.55, "west":3.0, "north":6.8, "east":3.35},
        {"south":6.3, "west":3.35, "north":6.55, "east":3.7},
        {"south":6.55, "west":3.35, "north":6.8, "east":3.7},
    ]
    
    hospitals = []
    seen_coords = set()
    
    for i, bbox in enumerate(chunks, start=1):
        print(f"Fetching chunk {i}/{len(chunks)}: {bbox}")
        
        overpass_query = f"""
        [out:json][timeout:90];
        (
          node["amenity"="hospital"]({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']});
          way["amenity"="hospital"]({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']});
          relation["amenity"="hospital"]({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']});
          
          node["amenity"="clinic"]({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']});
          way["amenity"="clinic"]({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']});
        );
        out body;
        >;
        out skel qt;
        """
        
        try:
            response = requests.post(
                overpass_url,
                data={"data": overpass_query},
                timeout=120
            )
            response.raise_for_status()
            data = response.json()
            
            for element in data.get('elements', []):
                tags = element.get('tags', {})
                
                
                if element.get('type') == 'node':
                    lat = element.get('lat')
                    lon = element.get('lon')
                elif element.get('type') == 'way' and 'center' in element:
                    lat = element['center']['lat']
                    lon = element['center']['lon']
                else:
                    continue
                
                if not lat or not lon:
                    continue
                
                
                coord_key = (round(lat, 4), round(lon, 4))
                if coord_key in seen_coords:
                    continue
                seen_coords.add(coord_key)
                
               
                name = tags.get('name', 'Unknown Hospital')
                amenity = tags.get('amenity', 'hospital')
                if name.lower() in ['hospital', 'clinic']:
                    name = tags.get('operator', name)
                
                specialties = ['general']
                if tags.get('emergency') == 'yes':
                    specialties.append('emergency')
                if 'healthcare:speciality' in tags:
                    specialties.extend(tags['healthcare:speciality'].split(';'))
                
                hospitals.append({
                    'hospital_id': f'HOSP_REAL_{len(hospitals):04d}',
                    'name': name,
                    'latitude': lat,
                    'longitude': lon,
                    'address': tags.get('addr:full', tags.get('addr:street', '')),
                    'city': tags.get('addr:city', 'Lagos'),
                    'amenity_type': amenity,
                    'emergency': tags.get('emergency', 'yes'),
                    'phone': tags.get('phone', tags.get('contact:phone', '')),
                    'website': tags.get('website', tags.get('contact:website', '')),
                    'operator': tags.get('operator', ''),
                    'specialties': ','.join(specialties),
                    'beds': tags.get('beds', ''),
                    'source': 'OpenStreetMap',
                    'osm_id': element.get('id', '')
                })
            
          
            time.sleep(2)
            
        except requests.exceptions.Timeout:
            print(f"Chunk {i} timed out. Try rerunning later or use a different server.")
        except requests.exceptions.RequestException as e:
            print(f"Error fetching chunk {i}: {e}")
    
    df = pd.DataFrame(hospitals)
    
    if df.empty:
        print("\nFailed to fetch any hospital data from OpenStreetMap")
    else:
        print(f"\n* Successfully fetched {len(df)} hospitals/clinics in Lagos!")
        print(df[['name', 'latitude', 'longitude', 'emergency']].head(10).to_string())
    
    return df




def enhance_hospital_data(df):
    """
    Enhance hospital data with estimated additional fields
    """
    if df.empty:
        return df
    
    print("\nEnhancing hospital data with estimates...")
    
    def estimate_capacity(row):
        name = row['name'].lower()
        if any(word in name for word in ['teaching', 'university', 'general', 'federal']):
            return 40  
        elif 'medical centre' in name or 'medical center' in name:
            return 30
        else:
            return 20  
    
    df['er_capacity'] = df.apply(estimate_capacity, axis=1)
    
 
    def estimate_trauma_level(row):
        name = row['name'].lower()
        if any(word in name for word in ['teaching', 'university']):
            return 1  
        elif any(word in name for word in ['general', 'federal', 'state']):
            return 2
        else:
            return 3
    
    df['trauma_level'] = df.apply(estimate_trauma_level, axis=1)
    
    return df

def save_hospital_data(df, filename="hospital_data_real.csv"):
    """Save hospital data to CSV"""
    if df.empty:
        print(" No data to save")
        return False
    
    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"\n* Saved {len(df)} hospitals to: {output_path}")
    
   
    json_path = OUTPUT_DIR / filename.replace('.csv', '.json')
    df.to_json(json_path, orient='records', indent=2)
    print(f"* Also saved as JSON: {json_path}")
    
    return True

def validate_hospital_data(df):
    """Validate the scraped hospital data"""
    if df.empty:
        return
    
    print("\n" + "="*60)
    print("HOSPITAL DATA VALIDATION")
    print("="*60)
    
    print(f"\nTotal hospitals: {len(df)}")
    print(f"With emergency services: {(df['emergency'] == 'yes').sum()}")
    print(f"With phone numbers: {df['phone'].str.len().gt(0).sum()}")
    print(f"With addresses: {df['address'].str.len().gt(0).sum()}")
    
    print("\nGeographic coverage:")
    print(f"  Latitude range: {df['latitude'].min():.4f} to {df['latitude'].max():.4f}")
    print(f"  Longitude range: {df['longitude'].min():.4f} to {df['longitude'].max():.4f}")
    
    print("\nTrauma level distribution:")
    print(df['trauma_level'].value_counts().sort_index())
    
    print("\nTop 10 hospitals by name:")
    for i, row in df.head(10).iterrows():
        print(f"  {row['name']} - {row['city']}")
    
    print("="*60)

def scrape_google_places_hospitals(api_key=None):
    """
    Alternative: Scrape using Google Places API
    Requires API key (paid service)
    """
    if not api_key:
        print("Google Places API requires an API key")
        print("Get one from: https://console.cloud.google.com/")
        return pd.DataFrame()
    
   
    url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    
    hospitals = []
    
   
    queries = [
        "hospitals in Lagos Nigeria",
        "emergency hospitals Lagos",
        "teaching hospitals Lagos"
    ]
    
    for query in queries:
        params = {
            "query": query,
            "key": api_key,
            "type": "hospital"
        }
        
        try:
            response = requests.get(url, params=params)
            data = response.json()
            
            for place in data.get('results', []):
                location = place.get('geometry', {}).get('location', {})
                
                hospitals.append({
                    'name': place.get('name'),
                    'latitude': location.get('lat'),
                    'longitude': location.get('lng'),
                    'address': place.get('formatted_address'),
                    'rating': place.get('rating'),
                    'place_id': place.get('place_id'),
                    'source': 'Google Places'
                })
            
            time.sleep(1)  # Rate limiting
            
        except Exception as e:
            print(f"Error with Google Places: {e}")
    
    return pd.DataFrame(hospitals)

def main():
    print("="*60)
    print("REAL HOSPITAL DATA SCRAPER FOR LAGOS, NIGERIA")
    print("="*60)
    print("\nThis script fetches REAL hospital data from OpenStreetMap")
    print("No API key required - completely free!\n")
  
    df = scrape_osm_hospitals_lagos()
    
    if df.empty:
        print("\nFailed to fetch hospital data")
        print("Please check your internet connection and try again")
        return
    
   
    df = enhance_hospital_data(df)
    
  
    validate_hospital_data(df)
    
 
    save_hospital_data(df)
    
    print("\n" + "="*60)

    print("="*60)
   
    print("="*60)
    print("Scraping complete!")

if __name__ == "__main__":
    main()
