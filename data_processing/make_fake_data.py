"""
Generates fake preprocessed output so the API + frontend can be tested
end-to-end before the real pipeline has been run.  DELETE this file's
output (or just re-run it) once real data exists — it is not part of
the actual pipeline.
"""

import numpy as np
import rasterio
from rasterio.transform import from_bounds

from config import PREPROCESSED_DIR, BBOX

WIDTH, HEIGHT = 300, 300
DATES = ["2026-08-01", "2026-08-26"]  # two dates so comparison can be tested too

transform = from_bounds(*BBOX, WIDTH, HEIGHT)
crs = "EPSG:4326"

BASE_PROFILE = {
    "driver": "GTiff",
    "height": HEIGHT,
    "width": WIDTH,
    "count": 1,
    "crs": crs,
    "transform": transform,
    "compress": "deflate",
}


def fake_terrain(seed, add_structure=False):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    base = 0.15 + 0.05 * np.sin(x / 20) * np.cos(y / 25)
    base += rng.normal(0, 0.01, size=(HEIGHT, WIDTH))
    if add_structure:
        # simulate a "new structure" appearing between the two dates
        base[120:150, 180:230] += 0.35
    return np.clip(base, 0, 1).astype(np.float32)


def write_band(path, array, dtype="float32", nodata=None):
    profile = BASE_PROFILE.copy()
    profile.update(dtype=dtype)
    if nodata is not None:
        profile.update(nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)


def make_date(date_str, add_structure):
    out_dir = PREPROCESSED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)

    b02 = fake_terrain(1, add_structure)
    b03 = fake_terrain(2, add_structure)
    b04 = fake_terrain(3, add_structure)
    b08 = fake_terrain(4, add_structure) + 0.2  # NIR usually brighter for vegetation
    b11 = fake_terrain(5, add_structure)
    b12 = fake_terrain(6, add_structure)

    ndvi = np.clip((b08 - b04) / (b08 + b04 + 1e-6), -1, 1).astype(np.float32)
    ndwi = np.clip((b03 - b08) / (b03 + b08 + 1e-6), -1, 1).astype(np.float32)
    cloud_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    write_band(out_dir / "B02_clean.tif", b02)
    write_band(out_dir / "B03_clean.tif", b03)
    write_band(out_dir / "B04_clean.tif", b04)
    write_band(out_dir / "B08_clean.tif", b08)
    write_band(out_dir / "B11_clean.tif", b11)
    write_band(out_dir / "B12_clean.tif", b12)
    write_band(out_dir / "NDVI.tif", ndvi)
    write_band(out_dir / "NDWI.tif", ndwi)
    write_band(out_dir / "cloud_mask.tif", cloud_mask, dtype="uint8", nodata=255)

    print(f"Wrote fake data for {date_str} -> {out_dir}")


if __name__ == "__main__":
    PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    make_date(DATES[0], add_structure=False)
    make_date(DATES[1], add_structure=True)  # second date has a fake "new structure"
    print("\nDone. Fake dates ready:", DATES)