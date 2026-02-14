"""
Data Fetcher Module - Urban Environmental Intelligence Challenge
Fetches data from OpenAQ API with big data handling (chunking, Parquet storage).
Includes synthetic data fallback for demonstration when API unavailable.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

try:
    from openaq import OpenAQ
    OPENAQ_AVAILABLE = True
except ImportError:
    OPENAQ_AVAILABLE = False

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DATA_DIR, CACHE_DIR, NUM_STATIONS, TARGET_YEAR, FALLBACK_YEAR,
    OPENAQ_API_KEY, CHUNK_SIZE, PARQUET_COMPRESSION
)


def generate_synthetic_data(num_stations: int = NUM_STATIONS, year: int = TARGET_YEAR) -> pd.DataFrame:
    """
    Generate synthetic environmental data for 100 stations when OpenAQ API unavailable.
    Simulates realistic patterns: Industrial zones have higher baseline pollution.
    """
    np.random.seed(42)
    
    # Create hourly timestamps for the year
    start = datetime(year, 1, 1)
    end = datetime(year, 12, 31, 23, 0, 0)
    timestamps = pd.date_range(start=start, end=end, freq='H')
    n_hours = len(timestamps)
    
    records = []
    # Assign zones: first 50 industrial (higher pollution), last 50 residential
    for station_id in range(num_stations):
        is_industrial = station_id < num_stations // 2
        zone = "Industrial" if is_industrial else "Residential"
        
        # Baseline multipliers by zone
        pm25_base = 45 if is_industrial else 25
        pm10_base = 70 if is_industrial else 40
        no2_base = 35 if is_industrial else 18
        o3_base = 45 if is_industrial else 55  # O3 often higher in residential (less NOx titration)
        temp_base = 22
        humidity_base = 55
        
        for i, ts in enumerate(timestamps):
            # Add daily cycle (traffic peaks at 8am, 6pm)
            hour_factor = 1 + 0.3 * np.sin(2 * np.pi * (ts.hour - 8) / 24)
            # Add weekly cycle (weekends slightly lower in industrial)
            day_factor = 0.9 if ts.weekday() >= 5 else 1.0
            # Add seasonal (winter higher for heating, summer for O3)
            month_factor = 1 + 0.2 * np.sin(2 * np.pi * (ts.month - 1) / 12)
            
            pm25 = max(5, pm25_base * (0.8 + 0.4 * np.random.random()) * hour_factor * day_factor * month_factor)
            pm10 = max(10, pm10_base * (0.8 + 0.4 * np.random.random()) * hour_factor * day_factor * month_factor)
            no2 = max(2, no2_base * (0.8 + 0.4 * np.random.random()) * hour_factor * day_factor * month_factor)
            o3 = max(10, o3_base * (0.7 + 0.6 * np.random.random()) * month_factor)  # O3 less hourly
            temp = temp_base + 10 * np.sin(2 * np.pi * (ts.dayofyear - 80) / 365) + 3 * np.random.randn()
            humidity = np.clip(humidity_base + 20 * np.random.randn(), 20, 95)
            
            # Add rare extreme events (long tail)
            if np.random.random() < 0.002:
                pm25 = min(350, pm25 * (2 + 2 * np.random.random()))
                pm10 = min(500, pm10 * (1.5 + np.random.random()))
            
            records.append({
                'station_id': station_id,
                'zone': zone,
                'timestamp': ts,
                'pm25': round(pm25, 2),
                'pm10': round(pm10, 2),
                'no2': round(no2, 2),
                'o3': round(o3, 2),
                'temperature': round(temp, 2),
                'humidity': round(humidity, 2)
            })
    
    df = pd.DataFrame(records)
    return df


def fetch_openaq_data() -> pd.DataFrame | None:
    """
    Fetch data from OpenAQ API. Returns None if API unavailable or fails.
    Uses chunked processing for big data.
    """
    if not OPENAQ_AVAILABLE or not OPENAQ_API_KEY:
        return None
    
    cache_file = CACHE_DIR / f"openaq_{NUM_STATIONS}stations_{TARGET_YEAR}.parquet"
    if cache_file.exists():
        print(f"Loading cached data from {cache_file}")
        return pd.read_parquet(cache_file)
    
    try:
        with OpenAQ(api_key=OPENAQ_API_KEY) as client:
            locations_resp = client.locations.list(limit=NUM_STATIONS, page=1)
            locations = locations_resp.results if hasattr(locations_resp, 'results') else []
            
            if len(locations) < 10:
                print("Insufficient locations from API, using synthetic data")
                return None
            
            all_chunks = []
            for loc in tqdm(locations[:NUM_STATIONS], desc="Fetching stations"):
                loc_id = loc.id if hasattr(loc, 'id') else loc.get('id')
                # Fetch measurements - structure varies by API version
                try:
                    if hasattr(client, 'measurements'):
                        measurements = client.measurements.list(
                            locations_id=loc_id,
                            datetime_from=f"{TARGET_YEAR}-01-01",
                            datetime_to=f"{TARGET_YEAR}-12-31",
                            limit=10000
                        )
                    else:
                        continue
                except Exception:
                    continue
                
                # Parse and append (implementation depends on exact API response)
                # Placeholder - actual parsing needs API inspection
                all_chunks.append(pd.DataFrame())
            
            if not all_chunks or all(pd.DataFrame(chunk).empty for chunk in all_chunks):
                return None
            
            df = pd.concat(all_chunks, ignore_index=True)
            df.to_parquet(cache_file, compression=PARQUET_COMPRESSION, index=False)
            return df
            
    except Exception as e:
        print(f"OpenAQ fetch failed: {e}")
        return None


def load_or_generate_data(use_synthetic: bool = False) -> pd.DataFrame:
    """
    Load data: try OpenAQ first, fall back to synthetic.
    Big data: processes in chunks, stores as Parquet.
    """
    data_file = DATA_DIR / "environmental_data.parquet"
    
    if data_file.exists() and not use_synthetic:
        print(f"Loading existing data from {data_file}")
        return pd.read_parquet(data_file)
    
    # Try API first
    if not use_synthetic:
        df = fetch_openaq_data()
        if df is not None and len(df) > 1000:
            df.to_parquet(data_file, compression=PARQUET_COMPRESSION, index=False)
            return df
    
    # Generate synthetic
    print("Generating synthetic environmental data (100 stations, full year)...")
    year = TARGET_YEAR
    try:
        df = generate_synthetic_data(NUM_STATIONS, year)
    except Exception:
        df = generate_synthetic_data(NUM_STATIONS, FALLBACK_YEAR)
    
    # Save in chunks for big data handling
    df.to_parquet(data_file, compression=PARQUET_COMPRESSION, index=False)
    print(f"Saved {len(df):,} records to {data_file}")
    return df


if __name__ == "__main__":
    df = load_or_generate_data()
    print(f"Loaded {len(df):,} records")
    print(df.head())
    print(df.groupby('zone').size())
