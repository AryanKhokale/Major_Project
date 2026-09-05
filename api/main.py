"""BorderWatch backend API.

Run from the Major_Project/ repo root:

    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import rasterio
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image

from comparison import COMPARISON_DIR
from data_processing.config import PREPROCESSED_DIR
from data_processing.tile_patches import PATCHES_DIR

AOIS = [
    {"id": "tanot", "name": "Tanot Sector", "region": "Rajasthan Border Belt"},
]

app = FastAPI(title="BorderWatch API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/aois")
def get_aois():
    return AOIS


@app.get("/api/dates")
def get_dates(aoi: str = Query(..., description="AOI id, e.g. tanot")):
    if aoi != "tanot":
        return []
    if not Path(PREPROCESSED_DIR).exists():
        return []
    return sorted(
        p.name
        for p in Path(PREPROCESSED_DIR).iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    )


@app.get("/api/preview/{date}")
def get_preview(date: str):
    folder = Path(PREPROCESSED_DIR) / date
    if not folder.exists():
        raise HTTPException(status_code=404, detail=f"No preprocessed data for date {date}")

    def read_band(name: str) -> np.ndarray:
        path = folder / name
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Missing {name} for date {date}")
        with rasterio.open(path) as src:
            band = src.read(1)
        return np.nan_to_num(band, nan=0.0)

    red = read_band("B04_clean.tif")
    green = read_band("B03_clean.tif")
    blue = read_band("B02_clean.tif")

    def normalize(band: np.ndarray) -> np.ndarray:
        positive = band[band > 0]
        high = np.percentile(positive, 98) if positive.size else 1.0
        band = np.clip(band, 0, high)
        if high <= 0:
            return band.astype(np.uint8)
        return (band / high * 255).astype(np.uint8)

    rgb = np.dstack([normalize(red), normalize(green), normalize(blue)])
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/patches/{date}/manifest")
def get_patch_manifest(date: str):
    manifest_path = PATCHES_DIR / date / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"No patch manifest for date {date}")
    return JSONResponse(content=json.loads(manifest_path.read_text(encoding="utf-8")))


@app.get("/api/comparison/{date_a}/{date_b}")
def get_comparison(date_a: str, date_b: str):
    pair_dir = COMPARISON_DIR / f"{date_a}_vs_{date_b}"
    status_path = pair_dir / "status_matrix.npy"
    stats_path = pair_dir / "stats.json"

    if not status_path.exists() or not stats_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Comparison not yet computed for {date_a} vs {date_b}",
        )

    status_matrix = np.load(status_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return {
        "statusMatrix": status_matrix.tolist(),
        "stats": stats,
    }
