from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
import io

from config import PREPROCESSED_DIR, PROJECT_ROOT

STACKED_DIR = PROJECT_ROOT / "Tanot_Stacked"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/dates")
def get_dates():
    if not Path(PREPROCESSED_DIR).exists():
        return []
    return sorted(p.name for p in Path(PREPROCESSED_DIR).iterdir() if p.is_dir())

@app.get("/api/preview/{date}")
def get_preview(date: str):
    folder = Path(PREPROCESSED_DIR) / date
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Date not found")

    def read_band(name):
        with rasterio.open(folder / name) as src:
            band = src.read(1)
        return np.nan_to_num(band, nan=0.0)  # cloud-masked pixels were saved as NaN

    red, green, blue = read_band("B04_clean.tif"), read_band("B03_clean.tif"), read_band("B02_clean.tif")

    def normalize(band):
        high = np.percentile(band[band > 0], 98) if np.any(band > 0) else 1
        band = np.clip(band, 0, high)
        return (band / high * 255).astype(np.uint8) if high > 0 else band.astype(np.uint8)

    rgb = np.dstack([normalize(red), normalize(green), normalize(blue)])
    img = Image.fromarray(rgb)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")

@app.get("/api/stacked/{date}/info")
def get_stacked_info(date: str):
    """Confirms the 6-band stacked file exists and is ready for the embeddings module."""
    path = STACKED_DIR / date / "stacked_6band.tif"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Stacked file not found for this date")
    with rasterio.open(path) as src:
        return {"path": str(path), "width": src.width, "height": src.height, "bands": src.count}