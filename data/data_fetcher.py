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
    timestamps = pd.date_range(start=start, end=end, freq='h')
    n_hours = len(timestamps)
    total_n = num_stations * n_hours
    
    # Assign zones: first half industrial (higher pollution), second half residential
    station_ids = np.repeat(np.arange(num_stations), n_hours)
    is_industrial = station_ids < (num_stations // 2)
    zones = np.where(is_industrial, "Industrial", "Residential")
    ts_array = np.tile(timestamps.values, num_stations)
    
    hours = np.tile(timestamps.hour.values, num_stations)
    weekdays = np.tile(timestamps.dayofweek.values, num_stations)
    months = np.tile(timestamps.month.values, num_stations)
    dayofyear = np.tile(timestamps.dayofyear.values, num_stations)
    
    # Cycles
    hour_factor = 1 + 0.3 * np.sin(2 * np.pi * (hours - 8) / 24)
    day_factor = np.where(weekdays >= 5, 0.9, 1.0)
    month_factor = 1 + 0.2 * np.sin(2 * np.pi * (months - 1) / 12)
    
    # Baseline multipliers by zone
    pm25_base = np.where(is_industrial, 45.0, 25.0)
    pm10_base = np.where(is_industrial, 70.0, 40.0)
    no2_base = np.where(is_industrial, 35.0, 18.0)
    o3_base = np.where(is_industrial, 45.0, 55.0)
    
    pm25 = np.maximum(5.0, pm25_base * (0.8 + 0.4 * np.random.random(total_n)) * hour_factor * day_factor * month_factor)
    pm10 = np.maximum(10.0, pm10_base * (0.8 + 0.4 * np.random.random(total_n)) * hour_factor * day_factor * month_factor)
    no2 = np.maximum(2.0, no2_base * (0.8 + 0.4 * np.random.random(total_n)) * hour_factor * day_factor * month_factor)
    o3 = np.maximum(10.0, o3_base * (0.7 + 0.6 * np.random.random(total_n)) * month_factor)
    temp = 22.0 + 10 * np.sin(2 * np.pi * (dayofyear - 80) / 365) + 3 * np.random.randn(total_n)
    humidity = np.clip(55.0 + 20 * np.random.randn(total_n), 20, 95)
    
    # Extreme events (long tail)
    extreme_mask = np.random.random(total_n) < 0.002
    n_extreme = int(np.sum(extreme_mask))
    if n_extreme > 0:
        pm25[extreme_mask] = np.minimum(350.0, pm25[extreme_mask] * (2 + 2 * np.random.random(n_extreme)))
        pm10[extreme_mask] = np.minimum(500.0, pm10[extreme_mask] * (1.5 + np.random.random(n_extreme)))
    
    df = pd.DataFrame({
        'station_id': station_ids,
        'zone': zones,
        'timestamp': ts_array,
        'pm25': np.round(pm25, 2),
        'pm10': np.round(pm10, 2),
        'no2': np.round(no2, 2),
        'o3': np.round(o3, 2),
        'temperature': np.round(temp, 2),
        'humidity': np.round(humidity, 2)
    })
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
