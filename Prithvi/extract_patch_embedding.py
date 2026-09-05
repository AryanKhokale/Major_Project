"""
Extract a single embedding vector per 224x224 patch using the PrithviMAE encoder.

Does not run the decoder or MAE masking. Model load + band normalization are
imported from inference.py.

Usage (from Major_Project/):
  python Prithvi/extract_patch_embedding.py
  python Prithvi/extract_patch_embedding.py --dates 2026-08-01
  python Prithvi/extract_patch_embedding.py --dates 2026-08-01 2026-08-26
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PRITHVI_DIR = Path(__file__).resolve().parent
REPO_ROOT = PRITHVI_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PRITHVI_DIR) not in sys.path:
    sys.path.insert(0, str(PRITHVI_DIR))

from comparison import EMBEDDINGS_PATH  # noqa: E402
from data_processing.tile_patches import PATCHES_DIR  # noqa: E402
from inference import (  # noqa: E402
    get_device,
    load_example,
    load_pretrained_cfg,
    load_prithvi_model,
)

DEFAULT_CONFIG = PRITHVI_DIR / "config.json"
DEFAULT_CHECKPOINT = PRITHVI_DIR / "Prithvi_EO_V1_100M.pt"


def list_patch_dates(patches_dir: Path = PATCHES_DIR) -> list[str]:
    if not patches_dir.exists():
        return []
    dates = []
    for p in sorted(patches_dir.iterdir()):
        if p.is_dir() and (p / "manifest.json").exists():
            dates.append(p.name)
    return dates


def load_manifest(date: str, patches_dir: Path = PATCHES_DIR) -> dict:
    path = patches_dir / date / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"No patch manifest for {date}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pool_encoder_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Mean-pool encoder tokens into one vector per sample.

    PrithviViT.forward_features returns (B, 1+N, D): CLS at index 0, then N
    spatial tokens (for 224px / 16px patches and T=1, N=14*14=196, D=768).
    CLS is not a trained classification token in this MAE, so we average the
    N patch tokens only -> (B, D).
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected encoder tokens (B, L, D), got {tuple(tokens.shape)}")
    if tokens.shape[1] < 2:
        raise ValueError(f"Encoder sequence too short to mean-pool patch tokens: {tuple(tokens.shape)}")
    return tokens[:, 1:, :].mean(dim=1)


def embed_paths(
    model: torch.nn.Module,
    file_paths: list[str],
    mean: list[float],
    std: list[float],
    device: torch.device,
    batch_size: int,
) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(file_paths), batch_size):
            batch_files = file_paths[start : start + batch_size]
            tensors = []
            for path in batch_files:
                arr, _ = load_example(file_paths=[path], mean=mean, std=std)
                tensors.append(torch.from_numpy(arr))
            x = torch.cat(tensors, dim=0).to(device)
            features = model.forward_features(x)
            pooled = pool_encoder_tokens(features[-1])
            embeddings.extend(pooled.cpu().numpy().astype(np.float32))
            print(f"    encoded {min(start + batch_size, len(file_paths))}/{len(file_paths)}")
    return embeddings


def extract_date(
    date: str,
    model: torch.nn.Module,
    mean: list[float],
    std: list[float],
    device: torch.device,
    batch_size: int,
    patches_dir: Path = PATCHES_DIR,
) -> pd.DataFrame:
    manifest = load_manifest(date, patches_dir)
    patches = manifest.get("patches") or []
    if not patches:
        print(f"  {date}: manifest has no patches, skipping")
        return pd.DataFrame(columns=["date", "patch_id", "embedding", "cloud_fraction"])

    file_paths = []
    records = []
    for patch in patches:
        patch_id = patch["patch_id"]
        file_path = Path(patch["file"])
        if not file_path.exists():
            file_path = patches_dir / date / f"{patch_id}.tif"
        if not file_path.exists():
            print(f"  warning: missing GeoTIFF for {patch_id}, skipping")
            continue
        file_paths.append(str(file_path))
        records.append(
            {
                "date": date,
                "patch_id": patch_id,
                "cloud_fraction": float(patch.get("cloud_fraction", 0.0)),
            }
        )

    print(f"  {date}: {len(file_paths)} patches")
    vectors = embed_paths(model, file_paths, mean, std, device, batch_size)
    rows = []
    for rec, vec in zip(records, vectors):
        rows.append(
            {
                "date": rec["date"],
                "patch_id": rec["patch_id"],
                "embedding": np.asarray(vec, dtype=np.float32).tolist(),
                "cloud_fraction": rec["cloud_fraction"],
            }
        )
    return pd.DataFrame(rows)


def write_parquet(new_df: pd.DataFrame, output_path: Path, replace_dates: list[str]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and replace_dates:
        existing = pd.read_parquet(output_path)
        keep = ~existing["date"].astype(str).isin(replace_dates)
        combined = pd.concat([existing.loc[keep], new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_parquet(output_path, index=False)
    return output_path


def run_embeddings(
    target_dates: list[str] | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    output_path: str | Path | None = None,
    batch_size: int = 4,
) -> Path:
    patches_dir = PATCHES_DIR
    available = list_patch_dates(patches_dir)
    if not available:
        raise FileNotFoundError(
            f"No dated folders with manifest.json under {patches_dir}. "
            "Run tiling first (python -m data_processing.tile_patches, or generate_sample_data.py)."
        )

    dates = list(target_dates) if target_dates else available
    unknown = [d for d in dates if d not in available]
    if unknown:
        raise FileNotFoundError(
            f"No patches for dates {unknown}. Available: {available}"
        )

    output_path = Path(output_path) if output_path else EMBEDDINGS_PATH
    device = get_device()
    config = load_pretrained_cfg(str(config_path))
    # Single-date 224x224 patches: one temporal frame. Pos embeddings are rebuilt.
    model = load_prithvi_model(
        config,
        str(checkpoint),
        device,
        num_frames=1,
        encoder_only=True,
    )
    print(f"Using {device}")
    print(f"Loaded checkpoint {checkpoint}")
    print(f"Dates: {dates}")

    frames = [
        extract_date(date, model, config["mean"], config["std"], device, batch_size, patches_dir)
        for date in dates
    ]
    new_df = pd.concat(frames, ignore_index=True)
    if new_df.empty:
        raise RuntimeError("No patches were encoded.")

    write_parquet(new_df, output_path, replace_dates=dates)
    print(f"Saved {len(new_df)} rows -> {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Extract Prithvi encoder embeddings for tiled patches.")
    parser.add_argument(
        "--dates",
        nargs="+",
        default=None,
        help="Date folders under Tanot_Patches/ (default: all dates with a manifest)",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to Prithvi config.json")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Path to .pt checkpoint")
    parser.add_argument("--output", default=None, help="Output parquet path (default: Tanot_Embeddings/embeddings.parquet)")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    run_embeddings(
        target_dates=args.dates,
        config_path=args.config,
        checkpoint=args.checkpoint,
        output_path=args.output,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
