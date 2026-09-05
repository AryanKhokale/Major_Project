import json
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import from_bounds
from requests.exceptions import ChunkedEncodingError, ConnectionError as RequestsConnectionError

from data_processing.cdse_auth import CDSEAuth
from data_processing.config import (
    BBOX,
    COLLECTION,
    DEFAULT_OFFSET,
    DEFAULT_SCALE,
    DOWNLOAD_ASSETS,
    MAX_CLOUD_COVER,
    RAW_DIR,
    SEARCH_LIMIT,
    STAC_URL,
    date_range,
)


def asset_https_url(asset):
    alternate = asset.extra_fields.get("alternate", {})
    https = alternate.get("https", {})
    return https.get("href")


def asset_metadata(asset):
    return {
        "scale": asset.extra_fields.get("raster:scale", DEFAULT_SCALE),
        "offset": asset.extra_fields.get("raster:offset", DEFAULT_OFFSET),
        "nodata": asset.extra_fields.get("nodata", 0),
        "crs": asset.extra_fields.get("proj:code", "EPSG:32642"),
    }


def utm_bounds(crs, bbox):
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    min_x, min_y = transformer.transform(bbox[0], bbox[1])
    max_x, max_y = transformer.transform(bbox[2], bbox[3])
    return min(min_x, max_x), min(min_y, max_y), max(min_x, max_x), max(min_y, max_y)


def download_remote_band(url, auth, temp_path, retries=3):
    for attempt in range(1, retries + 1):
        downloaded = 0
        headers = {"Authorization": f"Bearer {auth.get_token()}"}
        try:
            print(f"    fetch attempt {attempt}/{retries}...", flush=True)
            with requests.get(
                url, headers=headers, stream=True, timeout=(30, 600)
            ) as response:
                response.raise_for_status()
                total = int(response.headers.get("Content-Length", 0))
                with temp_path.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded * 100 // total
                            print(f"\r    downloaded {pct}%", end="", flush=True)
                if total and downloaded < total:
                    raise IOError(f"Incomplete download ({downloaded}/{total} bytes)")
                if total:
                    print(flush=True)
                return
        except (ChunkedEncodingError, RequestsConnectionError, IOError, requests.HTTPError) as exc:
            try:
                temp_path.unlink(missing_ok=True)
            except PermissionError:
                pass
            if attempt == retries:
                raise RuntimeError(f"Download failed after {retries} attempts: {exc}") from exc
            wait = attempt * 5
            print(f"\n    retrying in {wait}s ({exc})", flush=True)
            time.sleep(wait)


def read_clipped_band(url, auth, bbox, crs):
    min_x, min_y, max_x, max_y = utm_bounds(crs, bbox)
    temp_path = Path("_temp_band.jp2")
    temp_path.unlink(missing_ok=True)

    download_remote_band(url, auth, temp_path)

    try:
        with rasterio.open(temp_path) as src:
            window = from_bounds(min_x, min_y, max_x, max_y, src.transform)
            data = src.read(1, window=window, boundless=True, fill_value=0)
            transform = src.window_transform(window)
            out_crs = src.crs
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except PermissionError:
            pass # Windows GDAL lock issue; it will be overwritten or cleaned up later

    return data, transform, out_crs


def save_geotiff(path, data, transform, crs, nodata=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)


def search_items(start_date=None, end_date=None):
    catalog = Client.open(STAC_URL)
    query = catalog.search(
        collections=[COLLECTION],
        bbox=BBOX,
        datetime=date_range(start_date, end_date),
        query={"eo:cloud_cover": {"lt": MAX_CLOUD_COVER}},
        limit=SEARCH_LIMIT,
    )
    return list(query.items())


def download_bands(output_dir=RAW_DIR, start_date=None, end_date=None, target_dates=None):
    auth = CDSEAuth()
    auth.get_token()

    # If specific target_dates are provided, derive the search range from them
    if target_dates and not start_date and not end_date:
        start_date = min(target_dates)
        end_date = max(target_dates)

    items = search_items(start_date, end_date)

    # Filter to only keep items matching the exact target dates
    if target_dates:
        items = [item for item in items if item.datetime.strftime("%Y-%m-%d") in target_dates]

    print(f"Found {len(items)} products", flush=True)
    if target_dates:
        print(f"  Filtered to target dates: {target_dates}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"items": []}

    for item in items:
        acq_date = item.datetime.strftime("%Y-%m-%d")
        item_dir = output_dir / acq_date / item.id
        item_dir.mkdir(parents=True, exist_ok=True)

        item_record = {
            "id": item.id,
            "date": acq_date,
            "cloud_cover": item.properties.get("eo:cloud_cover"),
            "assets": {},
        }

        print(f"\n{item.id} ({acq_date})", flush=True)

        for asset_key in DOWNLOAD_ASSETS:
            if asset_key not in item.assets:
                print(f"  skip {asset_key} (not available)")
                continue

            asset = item.assets[asset_key]
            url = asset_https_url(asset)
            if not url:
                print(f"  skip {asset_key} (no HTTPS URL)")
                continue

            meta = asset_metadata(asset)
            out_path = item_dir / f"{asset_key}.tif"

            if out_path.exists():
                print(f"  exists {asset_key}")
                item_record["assets"][asset_key] = str(out_path)
                continue

            print(f"  downloading {asset_key}...", flush=True)

            data, transform, crs = read_clipped_band(
                url, auth, BBOX, meta["crs"]
            )
            save_geotiff(out_path, data, transform, crs, nodata=meta["nodata"])
            item_record["assets"][asset_key] = str(out_path)
            item_record["assets"][f"{asset_key}_meta"] = meta

        manifest["items"].append(item_record)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest: {manifest_path}")
    return manifest


if __name__ == "__main__":
    download_bands()
