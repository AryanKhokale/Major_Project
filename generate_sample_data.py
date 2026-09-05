"""TESTING TOOL ONLY — delete or ignore once real Sentinel-2 data exists.

Builds an internally consistent fake Tanot dataset for two dates so the API
and comparison.py can be exercised without Copernicus downloads.

Fake preprocessed rasters are 1568x1568 (7 x 224) so tiling at PATCH_SIZE=224
yields a 7x7 grid, not the 1x1 grid you get from a 300x300 image.

STAND-IN: Tanot_Embeddings/embeddings.parquet is synthetic. There is no
extract_patch_embedding.py / encoder-forward path in this repo yet
(Prithvi/inference.py only does masked reconstruction). Replace this
parquet with real patch embeddings when that script is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds

from comparison import compare_dates, load_embeddings, save_outputs, EMBEDDINGS_PATH
from data_processing.config import BBOX, PREPROCESSED_DIR, PROJECT_ROOT
from data_processing.stack_band import run_stacking
from data_processing.tile_patches import PATCH_SIZE, PATCHES_DIR, run_tiling

# Testing-only constants. 1568 = 7 * 224 so tiling produces a 7x7 patch grid.
SAMPLE_DATES = ("2026-08-01", "2026-08-26")
IMAGE_SIZE = 7 * PATCH_SIZE  # 1568; spec asked for ≥1500 so the grid is multi-patch
CRS = "EPSG:4326"
EMBEDDING_DIM = 768  # typical Prithvi-EO-1.0 encoder width; stand-in only
RNG_SEED = 42

BAND_FILES = [
    "B02_clean.tif",
    "B03_clean.tif",
    "B04_clean.tif",
    "B08_clean.tif",
    "B11_clean.tif",
    "B12_clean.tif",
    "NDVI.tif",
    "NDWI.tif",
]


def _profile(transform) -> dict:
    return {
        "driver": "GTiff",
        "height": IMAGE_SIZE,
        "width": IMAGE_SIZE,
        "count": 1,
        "dtype": "float32",
        "crs": CRS,
        "transform": transform,
        "nodata": np.nan,
        "compress": "deflate",
    }


def _write_preprocessed_date(date: str, rng: np.random.Generator, transform) -> None:
    out_dir = PREPROCESSED_DIR / date
    out_dir.mkdir(parents=True, exist_ok=True)

    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    yy = yy.astype(np.float32) / IMAGE_SIZE
    xx = xx.astype(np.float32) / IMAGE_SIZE
    date_shift = 0.0 if date == SAMPLE_DATES[0] else 0.04

    # A few cloudy blocks so some patches have non-zero cloud_fraction.
    cloud_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    cloud_mask[0:PATCH_SIZE, 0:PATCH_SIZE] = 1
    cloud_mask[2 * PATCH_SIZE : 3 * PATCH_SIZE, 4 * PATCH_SIZE : 5 * PATCH_SIZE] = 1

    profile = _profile(transform)
    for i, name in enumerate(BAND_FILES):
        base = 0.08 + 0.12 * i + 0.25 * yy + 0.15 * xx + date_shift
        noise = rng.normal(0.0, 0.01, size=(IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
        band = np.clip(base + noise, 0.0, 1.0).astype(np.float32)
        band[cloud_mask == 1] = np.nan
        path = out_dir / name
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(band, 1)
        print(f"  wrote {path}")

    mask_profile = profile.copy()
    mask_profile.update(dtype="uint8", nodata=255)
    mask_path = out_dir / "cloud_mask.tif"
    with rasterio.open(mask_path, "w", **mask_profile) as dst:
        dst.write(cloud_mask, 1)
    print(f"  wrote {mask_path}")


def write_fake_preprocessed() -> None:
    print("\n[1/4] Fake preprocessed GeoTIFFs")
    PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = BBOX
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, IMAGE_SIZE, IMAGE_SIZE)
    rng = np.random.default_rng(RNG_SEED)
    for date in SAMPLE_DATES:
        print(f"\n  {date} ({IMAGE_SIZE}x{IMAGE_SIZE})")
        _write_preprocessed_date(date, rng, transform)
    print("  preprocessed: ok")


def write_fake_embeddings() -> Path:
    """Stand-in for extract_patch_embedding.py (does not exist in this repo)."""
    print("\n[4/4] Fake embeddings.parquet (stand-in for real Prithvi extraction)")
    out_path = EMBEDDINGS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RNG_SEED + 1)
    rows = []

    # One shared latent per grid cell, then a small date-B offset.
    # A handful of cells get a large shift so comparison.py reports CHANGE.
    base_by_rc: dict[tuple[int, int], np.ndarray] = {}
    changed_cells = {(1, 1), (3, 5), (5, 2)}

    for date in SAMPLE_DATES:
        manifest_path = PATCHES_DIR / date / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Expected tiling output at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for patch in manifest["patches"]:
            rc = (int(patch["row"]), int(patch["col"]))
            if rc not in base_by_rc:
                vec = rng.normal(0.0, 0.3, size=EMBEDDING_DIM).astype(np.float32)
                vec /= np.linalg.norm(vec) + 1e-8
                base_by_rc[rc] = vec
            embedding = base_by_rc[rc].copy()
            if date == SAMPLE_DATES[1]:
                embedding = embedding + rng.normal(0.0, 0.01, size=EMBEDDING_DIM).astype(np.float32)
                if rc in changed_cells:
                    delta = rng.normal(0.0, 1.0, size=EMBEDDING_DIM).astype(np.float32)
                    delta = delta / (np.linalg.norm(delta) + 1e-8) * 1.2
                    embedding = embedding + delta
            rows.append(
                {
                    "date": date,
                    "patch_id": patch["patch_id"],
                    "embedding": embedding.astype(np.float32),
                    "cloud_fraction": float(patch["cloud_fraction"]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(f"  wrote {out_path} ({len(df)} rows, dim={EMBEDDING_DIM})")
    print("  NOTE: replace this file when a real embedding-extraction script exists.")
    return out_path


def run_comparison(embeddings_path: Path) -> None:
    print("\n[comparison] comparison.py on fake embeddings")
    df = load_embeddings(embeddings_path)
    long_df, dist_matrix, status_matrix, coverage = compare_dates(
        df, SAMPLE_DATES[0], SAMPLE_DATES[1]
    )
    out_dir = save_outputs(
        long_df, dist_matrix, status_matrix, SAMPLE_DATES[0], SAMPLE_DATES[1], coverage
    )
    print(f"  comparison: ok -> {out_dir}")
    print(f"  grid_shape: {list(status_matrix.shape)}")


def main() -> None:
    print("generate_sample_data.py - testing fixture, not production data")
    print(f"PROJECT_ROOT={PROJECT_ROOT}")
    print(f"image {IMAGE_SIZE}x{IMAGE_SIZE} -> expected grid {IMAGE_SIZE // PATCH_SIZE}x{IMAGE_SIZE // PATCH_SIZE}")

    write_fake_preprocessed()

    print("\n[2/4] stack_band.run_stacking (real stacking code)")
    n_stacked = run_stacking(target_dates=list(SAMPLE_DATES))
    print(f"  stacked: {n_stacked} date(s)")

    print("\n[3/4] tile_patches.run_tiling (real tiling code)")
    n_kept = run_tiling(target_dates=list(SAMPLE_DATES))
    print(f"  patches kept: {n_kept}")

    embeddings_path = write_fake_embeddings()
    run_comparison(embeddings_path)
    print("\nSuccess: all sample-data stages completed.")


if __name__ == "__main__":
    main()
