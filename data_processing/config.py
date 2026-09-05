from datetime import datetime, timedelta
from pathlib import Path

# Region of interest: Tanot, Rajasthan
BBOX = [69.92, 27.60, 70.42, 28.06]  # [min_lon, min_lat, max_lon, max_lat]

# Directories
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "Tanot_Raw_Bands"
PREPROCESSED_DIR = PROJECT_ROOT / "Tanot_Preprocessed"
LEGACY_PREVIEW_DIR = PROJECT_ROOT / "Tanot_Sentinel_Data"

# STAC
STAC_URL = "https://stac.dataspace.copernicus.eu/v1"
COLLECTION = "sentinel-2-l2a"

# Search window
LOOKBACK_DAYS = 7
SEARCH_LIMIT = 100
MAX_CLOUD_COVER = 80

# Bands to download (STAC asset keys)
BANDS_10M = ["B02_10m", "B03_10m", "B04_10m", "B08_10m"]
BANDS_20M = ["B11_20m", "B12_20m", "SCL_20m"]
DOWNLOAD_ASSETS = BANDS_10M + BANDS_20M

# Scene Classification Layer values to mask out
SCL_INVALID = {0, 1, 3, 8, 9, 10, 11}

# Reflectance conversion defaults (overridden per-asset when available)
DEFAULT_SCALE = 0.0001
DEFAULT_OFFSET = -0.1

# Preprocessing
DENOISE_STRENGTH = 0.04


def date_range(start_date=None, end_date=None):
    if start_date is not None and end_date is not None:
        return f"{start_date}/{end_date}"
    today = datetime.utcnow().date()
    start = today - timedelta(days=LOOKBACK_DAYS)
    return f"{start}/{today}"
