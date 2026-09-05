"""
Stack the 6 cleaned bands (B02, B03, B04, B08, B11, B12) for each date into
a single 6-band GeoTIFF, in the exact order Prithvi-EO-1.0 expects:
Blue, Green, Red, NIR, SWIR1, SWIR2.

Run this after preprocessing/pipeline.py has produced all 6 *_clean.tif
files for a date. Output goes to Tanot_Stacked/{date}/stacked_6band.tif.
"""

from pathlib import Path

import numpy as np
import rasterio

from data_processing.config import PREPROCESSED_DIR, PROJECT_ROOT

# Order matters: this must match Prithvi's config.json "bands" order
# (B02=Blue, B03=Green, B04=Red, B08=NIR, B11=SWIR1, B12=SWIR2)
BAND_ORDER = ["B02_clean.tif", "B03_clean.tif", "B04_clean.tif",
              "B08_clean.tif", "B11_clean.tif", "B12_clean.tif"]

STACKED_DIR = PROJECT_ROOT / "Tanot_Stacked"


def stack_date(date_dir, output_dir):
    """Stack the 6 cleaned bands for one date folder into one GeoTIFF."""
    band_paths = [date_dir / name for name in BAND_ORDER]

    missing = [p.name for p in band_paths if not p.exists()]
    if missing:
        print(f"  skipping {date_dir.name}: missing {missing}")
        return False

    bands = []
    profile = None
    for path in band_paths:
        with rasterio.open(path) as src:
            band = src.read(1)
            if profile is None:
                profile = src.profile.copy()
            else:
                # sanity check: every band must share the same grid
                if src.width != profile["width"] or src.height != profile["height"]:
                    print(f"  ERROR: {path.name} shape mismatch "
                          f"({src.width}x{src.height} vs "
                          f"{profile['width']}x{profile['height']}) — "
                          f"check resampling in pipeline.py")
                    return False
            bands.append(band)

    stacked = np.stack(bands, axis=0)  # (6, H, W)

    # Replace NaNs (from cloud-masked pixels) with 0 before feeding to Prithvi;
    # cloud_mask.tif should still be used later to drop/flag affected patches
    stacked = np.nan_to_num(stacked, nan=0.0)

    profile.update(count=6, dtype="float32", compress="deflate")

    out_dir = output_dir / date_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stacked_6band.tif"

    with rasterio.open(out_path, "w", **profile) as dst:
        for i, band in enumerate(stacked, start=1):
            dst.write(band.astype("float32"), i)
        # record band order in tags so it's never ambiguous later
        dst.update_tags(bands="B02,B03,B04,B08,B11,B12",
                         band_meaning="Blue,Green,Red,NIR,SWIR1,SWIR2")

    print(f"  saved {out_path}")
    return True


def run_stacking(preprocessed_dir=PREPROCESSED_DIR, output_dir=STACKED_DIR, target_dates=None):
    preprocessed_dir = Path(preprocessed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stacked_count = 0
    for date_dir in sorted(preprocessed_dir.iterdir()):
        if not date_dir.is_dir() or date_dir.name == "__pycache__":
            continue
        if target_dates and date_dir.name not in target_dates:
            continue
        print(f"\nStacking {date_dir.name}")
        if stack_date(date_dir, output_dir):
            stacked_count += 1

    print(f"\nStacked {stacked_count} date(s) -> {output_dir}")
    return stacked_count


if __name__ == "__main__":
    run_stacking()