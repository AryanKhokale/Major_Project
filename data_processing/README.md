# Data Processing Pipeline

Sentinel-2 L2A download and preprocessing pipeline for the Tanot region.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create credentials file:

```bash
copy .env.example .env
```

3. Add your Copernicus Data Space credentials to `.env`:

```env
CDSE_USERNAME=your_email@example.com
CDSE_PASSWORD=your_password_here
```

Register for a free account at https://dataspace.copernicus.eu/

## Run

From this `data_processing/` folder:

```bash
python run_pipeline.py --step all
```

Other steps:

```bash
python run_pipeline.py --step auth
python run_pipeline.py --step download
python run_pipeline.py --step preprocess
python run_pipeline.py --step cleanup
```

## Outputs

- `Tanot_Preprocessed/{date}/` — cleaned bands, NDVI, NDWI, cloud mask (GeoTIFF)
- `Tanot_Raw_Bands/` — temporary raw downloads (deleted after successful cleanup)

## Legacy script

- `raw_data.py` — original PNG preview downloader (kept for reference)

## New pipeline files

- `raw_bands.py` — downloads real L2A spectral bands
- `preprocessing/` — cloud masking, denoising, index generation
- `run_pipeline.py` — orchestrates the full workflow
