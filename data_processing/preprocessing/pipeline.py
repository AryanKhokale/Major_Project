from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from skimage.restoration import denoise_bilateral

from data_processing.config import (
    BANDS_10M,
    BANDS_20M,
    DEFAULT_OFFSET,
    DEFAULT_SCALE,
    DENOISE_STRENGTH,
    PREPROCESSED_DIR,
    RAW_DIR,
    SCL_INVALID,
)


def to_reflectance(data, scale=DEFAULT_SCALE, offset=DEFAULT_OFFSET):
    return data.astype(np.float32) * scale + offset


def load_band(path):
    with rasterio.open(path) as src:
        return src.read(1), src.transform, src.crs, src.profile


def resample_to_match(source, src_transform, src_crs, target_shape, target_transform, target_crs):
    destination = np.zeros(target_shape, dtype=np.float32)
    reproject(
        source=source,
        destination=destination,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear,
    )
    return destination


def build_cloud_mask(scl, valid_shape=None):
    mask = np.isin(scl, list(SCL_INVALID))
    if valid_shape is not None and mask.shape != valid_shape:
        mask = mask.astype(np.float32)
    return mask


def denoise_band(band, mask):
    cleaned = band.copy()
    valid = ~mask
    if not np.any(valid):
        return cleaned

    normalized = band.copy()
    low, high = np.percentile(normalized[valid], (2, 98))
    if high > low:
        normalized = np.clip((normalized - low) / (high - low), 0, 1)
    else:
        normalized = np.clip(normalized, 0, 1)

    denoised = denoise_bilateral(
        normalized,
        sigma_color=DENOISE_STRENGTH,
        sigma_spatial=3,
        channel_axis=None,
    )

    cleaned[valid] = denoised[valid] * (high - low) + low if high > low else denoised[valid]
    
    # Cloud pixels are set to NaN. 
    # Do NOT artificially inpaint them; preserve scientific data integrity.
    cleaned[mask] = np.nan
    return cleaned


def compute_ndvi(red, nir):
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / denom
    ndvi[denom == 0] = np.nan
    return np.clip(ndvi, -1, 1)


def compute_ndwi(green, nir):
    denom = green + nir
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (green - nir) / denom
    ndwi[denom == 0] = np.nan
    return np.clip(ndwi, -1, 1)


def mosaic_same_date(item_dirs, band_key):
    paths = []
    for item_dir in item_dirs:
        band_path = item_dir / f"{band_key}.tif"
        if band_path.exists():
            paths.append(band_path)

    if not paths:
        return None, None, None

    datasets = [rasterio.open(p) for p in paths]
    try:
        mosaic, transform = merge(datasets, method="first")
        profile = datasets[0].profile.copy()
        profile.update(
            {
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": transform,
                "count": 1,
                "dtype": "float32",
                "nodata": np.nan,
                "compress": "deflate",
            }
        )
        return mosaic[0], transform, profile
    finally:
        for ds in datasets:
            ds.close()


def process_date(date_dir, output_dir):
    item_dirs = [p for p in date_dir.iterdir() if p.is_dir()]
    if not item_dirs:
        return False

    print(f"\nProcessing {date_dir.name} ({len(item_dirs)} tiles)")

    b02, transform, profile = mosaic_same_date(item_dirs, "B02_10m")
    b03, _, _ = mosaic_same_date(item_dirs, "B03_10m")
    b04, _, _ = mosaic_same_date(item_dirs, "B04_10m")
    b08, _, _ = mosaic_same_date(item_dirs, "B08_10m")
    scl, scl_transform, _ = mosaic_same_date(item_dirs, "SCL_20m")

    # --- ADDED: mosaic SWIR1 (B11) and SWIR2 (B12), both natively 20m ---
    b11, b11_transform, b11_profile = mosaic_same_date(item_dirs, "B11_20m")
    b12, b12_transform, b12_profile = mosaic_same_date(item_dirs, "B12_20m")

    if b04 is None or b08 is None:
        print("  missing required bands, skipping")
        return False

    b02 = to_reflectance(b02.astype(np.float32))
    b03 = to_reflectance(b03.astype(np.float32)) if b03 is not None else None
    b04 = to_reflectance(b04.astype(np.float32))
    b08 = to_reflectance(b08.astype(np.float32))

    target_shape = b04.shape
    crs = profile["crs"]

    if scl is not None:
        scl_resampled = resample_to_match(
            scl.astype(np.float32),
            scl_transform,
            profile["crs"],
            target_shape,
            transform,
            crs,
        )
        cloud_mask = build_cloud_mask(scl_resampled.astype(np.int16))
    else:
        cloud_mask = np.zeros(target_shape, dtype=bool)

    b02_clean = denoise_band(b02, cloud_mask)
    b04_clean = denoise_band(b04, cloud_mask)
    b08_clean = denoise_band(b08, cloud_mask)
    b03_clean = denoise_band(b03, cloud_mask) if b03 is not None else None

    # --- ADDED: resample SWIR bands from 20m onto the 10m target grid,
    # convert to reflectance, then denoise using the same cloud mask ---
    b11_clean = None
    if b11 is not None:
        b11_resampled = resample_to_match(
            b11.astype(np.float32), b11_transform, b11_profile["crs"],
            target_shape, transform, crs,
        )
        b11_resampled = to_reflectance(b11_resampled)
        b11_clean = denoise_band(b11_resampled, cloud_mask)

    b12_clean = None
    if b12 is not None:
        b12_resampled = resample_to_match(
            b12.astype(np.float32), b12_transform, b12_profile["crs"],
            target_shape, transform, crs,
        )
        b12_resampled = to_reflectance(b12_resampled)
        b12_clean = denoise_band(b12_resampled, cloud_mask)

    ndvi = compute_ndvi(b04_clean, b08_clean)
    ndvi[cloud_mask] = np.nan

    ndwi = None
    if b03_clean is not None:
        ndwi = compute_ndwi(b03_clean, b08_clean)
        ndwi[cloud_mask] = np.nan

    out_dir = output_dir / date_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "B02_clean.tif": b02_clean,
        "B04_clean.tif": b04_clean,
        "B08_clean.tif": b08_clean,
        "NDVI.tif": ndvi,
        "cloud_mask.tif": cloud_mask.astype(np.uint8),
    }
    if b03_clean is not None:
        outputs["B03_clean.tif"] = b03_clean
    if ndwi is not None:
        outputs["NDWI.tif"] = ndwi
    # --- ADDED: write out SWIR1/SWIR2, now resampled to the 10m grid ---
    if b11_clean is not None:
        outputs["B11_clean.tif"] = b11_clean
    if b12_clean is not None:
        outputs["B12_clean.tif"] = b12_clean

    for name, array in outputs.items():
        out_path = out_dir / name
        out_profile = profile.copy()
        out_profile.update(dtype="float32", nodata=np.nan)
        if name == "cloud_mask.tif":
            out_profile.update(dtype="uint8", nodata=255)

        with rasterio.open(out_path, "w", **out_profile) as dst:
            dst.write(array.astype(out_profile["dtype"]), 1)

        print(f"  saved {name}")

    return True


def run_preprocessing(raw_dir=RAW_DIR, output_dir=PREPROCESSED_DIR, target_dates=None):
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for date_dir in sorted(raw_dir.iterdir()):
        if not date_dir.is_dir() or date_dir.name == "__pycache__":
            continue
        if target_dates and date_dir.name not in target_dates:
            continue
        if process_date(date_dir, output_dir):
            processed += 1

    print(f"\nPreprocessed {processed} date(s) -> {output_dir}")
    return processed