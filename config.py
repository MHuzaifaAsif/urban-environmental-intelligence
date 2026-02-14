import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data_store"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / "cache"

# Create directories
for d in [DATA_DIR, OUTPUT_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# OpenAQ API
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "")

# Analysis Parameters
NUM_STATIONS = 100
TARGET_YEAR = 2025
FALLBACK_YEAR = 2024  

# PM2.5=2, PM10=1, NO2=7, O3=9, Temperature varies, Humidity varies
ENV_PARAMETERS = ["pm25", "pm10", "no2", "o3", "temperature", "humidity"]

# Health thresholds (WHO/EPA guidelines)
PM25_HEALTH_THRESHOLD = 35  
PM25_EXTREME_HAZARD = 200   

# Big Data settings
CHUNK_SIZE = 100_000  
PARQUET_COMPRESSION = "snappy"
