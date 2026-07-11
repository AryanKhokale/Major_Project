from pystac_client import Client
from datetime import datetime, timedelta
import os
import requests

# -----------------------------
# Configuration
# -----------------------------
OUTPUT_DIR = "Tanot_Sentinel_Data"

bbox = [
    69.92,
    27.60,
    70.42,
    28.06
]

# -----------------------------
# Connect to STAC
# -----------------------------
catalog = Client.open(
    "https://stac.dataspace.copernicus.eu/v1"
)

# -----------------------------
# Last 5 days
# -----------------------------
today = datetime.utcnow().date()
start_date = today - timedelta(days=5)

date_range = f"{start_date}/{today}"

print("Searching:", date_range)

search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox,
    datetime=date_range,
    limit=100
)

items = list(search.items())

print(f"Found {len(items)} products")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Download helper
# -----------------------------
def download(url, save_path):
    r = requests.get(url, stream=True)

    if r.status_code != 200:
        print("Failed:", url)
        return

    with open(save_path, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            if chunk:
                f.write(chunk)

# -----------------------------
# Download images
# -----------------------------
for item in items:

    acquisition_date = item.datetime.strftime("%Y-%m-%d")

    folder = os.path.join(OUTPUT_DIR, acquisition_date)
    os.makedirs(folder, exist_ok=True)

    # Use preview if available
    if "rendered_preview" in item.assets:
        asset = item.assets["rendered_preview"]
    elif "thumbnail" in item.assets:
        asset = item.assets["thumbnail"]
    else:
        print("No preview for", item.id)
        continue

    filename = item.id + ".png"

    save_path = os.path.join(folder, filename)

    print("Downloading", filename)

    download(asset.href, save_path)

print("Done.")