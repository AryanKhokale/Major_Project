"""
Tile each date's stacked_6band.tif into 224x224 patches, dropping any patch
where cloud coverage (from cloud_mask.tif) exceeds CLOUD_THRESHOLD.

Each kept patch is saved as its own small GeoTIFF, plus a manifest.json per
date recording patch_id, pixel offset, centroid lat/lon, and cloud_fraction —
ready to feed into extract_patch_embedding.py next.

Output: Tanot_Patches/{date}/{patch_id}.tif
        Tanot_Patches/{date}/manifest.json
"""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform as warp_transform

from data_processing.config import PROJECT_ROOT, PREPROCESSED_DIR

STACKED_DIR = PROJECT_ROOT / "Tanot_Stacked"
PATCHES_DIR = PROJECT_ROOT / "Tanot_Patches"

PATCH_SIZE = 224
CLOUD_THRESHOLD = 1.0  # Keep all patches since clouds are now inpainted


def patch_centroid_lonlat(window_transform, patch_size, src_crs):
    """Compute the lon/lat centroid of a patch window."""
    cx_px, cy_px = patch_size / 2, patch_size / 2
    cx, cy = window_transform * (cx_px, cy_px)
    lon, lat = warp_transform(src_crs, "EPSG:4326", [cx], [cy])
    return lon[0], lat[0]


def tile_date(date_dir, cloud_mask_path, output_dir, date_label):
    stacked_path = date_dir / "stacked_6band.tif"
    if not stacked_path.exists():
        print(f"  skipping {date_label}: no stacked_6band.tif")
        return 0

    if not cloud_mask_path.exists():
        print(f"  skipping {date_label}: no cloud_mask.tif")
        return 0

    out_dir = output_dir / date_label
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"date": date_label, "patch_size": PATCH_SIZE,
                "cloud_threshold": CLOUD_THRESHOLD, "patches": []}

    with rasterio.open(stacked_path) as src, rasterio.open(cloud_mask_path) as mask_src:
        width, height = src.width, src.height
        profile = src.profile.copy()
        crs = src.crs

        n_rows = height // PATCH_SIZE
        n_cols = width // PATCH_SIZE

        kept, dropped = 0, 0

        for row in range(n_rows):
            for col in range(n_cols):
                row_off = row * PATCH_SIZE
                col_off = col * PATCH_SIZE
                window = Window(col_off, row_off, PATCH_SIZE, PATCH_SIZE)

                mask_patch = mask_src.read(1, window=window)
                cloud_fraction = float(np.mean(mask_patch != 0))

                if cloud_fraction > CLOUD_THRESHOLD:
                    dropped += 1
                    continue

                data = src.read(window=window)  # (6, 224, 224)
                if data.shape[1:] != (PATCH_SIZE, PATCH_SIZE):
                    dropped += 1
                    continue

                window_transform = src.window_transform(window)
                lon, lat = patch_centroid_lonlat(window_transform, PATCH_SIZE, crs)

                patch_id = f"{date_label}_r{row:03d}_c{col:03d}"
                patch_profile = profile.copy()
                patch_profile.update(
                    height=PATCH_SIZE, width=PATCH_SIZE,
                    transform=window_transform, count=6,
                )

                out_path = out_dir / f"{patch_id}.tif"
                with rasterio.open(out_path, "w", **patch_profile) as dst:
                    dst.write(data)

                manifest["patches"].append({
                    "patch_id": patch_id,
                    "row": row, "col": col,
                    "lon": lon, "lat": lat,
                    "cloud_fraction": cloud_fraction,
                    "file": str(out_path),
                })
                kept += 1

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"  {date_label}: kept {kept} patches, dropped {dropped} (cloud > {CLOUD_THRESHOLD*100:.0f}%)")
    return kept


def run_tiling(stacked_dir=STACKED_DIR, preprocessed_dir=PREPROCESSED_DIR, output_dir=PATCHES_DIR, target_dates=None):
    stacked_dir = Path(stacked_dir)
    preprocessed_dir = Path(preprocessed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_kept = 0
    for date_dir in sorted(stacked_dir.iterdir()):
        if not date_dir.is_dir() or date_dir.name == "__pycache__":
            continue
        if target_dates and date_dir.name not in target_dates:
            continue
        date_label = date_dir.name
        cloud_mask_path = preprocessed_dir / date_label / "cloud_mask.tif"
        print(f"\nTiling {date_label}")
        total_kept += tile_date(date_dir, cloud_mask_path, output_dir, date_label)

    print(f"\nTotal patches kept across all dates: {total_kept}")
    return total_kept


if __name__ == "__main__":
    run_tiling()