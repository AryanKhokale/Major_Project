"""
Compare two dates (or two composite windows) of patch embeddings.

Improvements over the original:
  - Graceful partial comparison: does NOT crash when some patches are missing
  - Coverage reporting: stats.json includes coverage percentage
  - Composite support: can load composited.parquet for cloud-resilient comparison
  - Cosine similarity option alongside L2 distance

Usage:
  python comparison.py --date-a 2026-07-06 --date-b 2026-08-15
  python comparison.py --composite --list-dates
  python comparison.py --composite --date-a 2026-07-06_to_2026-07-11 --date-b 2026-08-09_to_2026-08-15
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.config import PROJECT_ROOT

EMBEDDINGS_PATH = PROJECT_ROOT / "Tanot_Embeddings" / "embeddings.parquet"
COMPOSITED_PATH = PROJECT_ROOT / "Tanot_Embeddings" / "composited.parquet"
COMPARISON_DIR = PROJECT_ROOT / "Tanot_Comparison"

MIN_COMMON_VALID_RATIO = 0.80
CHANGE_THRESHOLD = 0.695

_RC_RE = re.compile(r"r(?P<row>\d+)_c(?P<col>\d+)", re.IGNORECASE)


def _parse_row_col(patch_id: str) -> tuple[int, int]:
    m = _RC_RE.search(str(patch_id))
    if not m:
        raise ValueError(f"Could not parse row/col from patch_id='{patch_id}'")
    return int(m.group("row")), int(m.group("col"))


def _to_vec(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Embedding must be 1D. Got shape {arr.shape}")
    return arr


def _normalize_date_col(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_embeddings(path: Path = EMBEDDINGS_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path}")

    df = pd.read_parquet(path)
    required = {"date", "patch_id", "embedding"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in embeddings parquet: {sorted(missing)}")

    rows, cols = zip(*df["patch_id"].map(_parse_row_col))
    df = df.copy()
    df["date"] = _normalize_date_col(df["date"])
    df["row"] = np.array(rows, dtype=np.int32)
    df["col"] = np.array(cols, dtype=np.int32)
    df["embedding"] = df["embedding"].map(_to_vec)
    return df


def get_available_dates(df: pd.DataFrame) -> list[str]:
    return sorted(df["date"].dropna().astype(str).unique().tolist())


def get_patch_coverage(df: pd.DataFrame, date: str) -> dict:
    """Return coverage info for a single date/window."""
    sub = df[df["date"] == date]
    return {
        "date": date,
        "num_patches": len(sub),
        "rows": int(sub["row"].nunique()) if not sub.empty else 0,
        "cols": int(sub["col"].nunique()) if not sub.empty else 0,
        "mean_cloud_fraction": float(sub["cloud_fraction"].mean()) if "cloud_fraction" in sub.columns and not sub.empty else None,
    }


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare_dates(
    df: pd.DataFrame,
    date_a: str,
    date_b: str,
    metric: str = "l2",
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """
    Compare embeddings between two dates/windows.

    Returns:
        long_df     : DataFrame with columns [row, col, distance]
        dist_matrix : 2D numpy array (spatial grid of distances, NaN for gaps)
        coverage    : dict with coverage statistics
    """
    date_a = str(date_a).strip()
    date_b = str(date_b).strip()

    a = df.loc[df["date"] == date_a, ["row", "col", "embedding", "cloud_fraction"]].rename(
        columns={"embedding": "embedding_a", "cloud_fraction": "cloud_fraction_a"}
    )
    b = df.loc[df["date"] == date_b, ["row", "col", "embedding", "cloud_fraction"]].rename(
        columns={"embedding": "embedding_b", "cloud_fraction": "cloud_fraction_b"}
    )

    available = get_available_dates(df)

    if a.empty:
        print(f"⚠️  No patches found for date_a='{date_a}'.")
        print(f"   Available: {available}")
    if b.empty:
        print(f"⚠️  No patches found for date_b='{date_b}'.")
        print(f"   Available: {available}")

    # All unique grid positions across both dates
    all_positions_a = set(zip(a["row"], a["col"])) if not a.empty else set()
    all_positions_b = set(zip(b["row"], b["col"])) if not b.empty else set()
    union_positions = all_positions_a | all_positions_b

    # Inner join — only patches present in BOTH dates
    merged = a.merge(b, on=["row", "col"], how="inner")

    merged["valid_ratio_a"] = 1.0 - merged["cloud_fraction_a"]
    merged["valid_ratio_b"] = 1.0 - merged["cloud_fraction_b"]
    merged["common_valid"] = (merged["valid_ratio_a"] >= MIN_COMMON_VALID_RATIO) & (merged["valid_ratio_b"] >= MIN_COMMON_VALID_RATIO)

    common_valid_count = merged["common_valid"].sum()
    unknown_count = len(union_positions) - common_valid_count

    # Coverage stats
    coverage = {
        "patches_date_a": len(a),
        "patches_date_b": len(b),
        "total_unique_positions": len(union_positions),
        "matched_positions": len(merged),
        "common_valid_positions": int(common_valid_count),
        "unknown_positions": int(unknown_count),
        "only_in_a": len(all_positions_a - all_positions_b),
        "only_in_b": len(all_positions_b - all_positions_a),
        "coverage_pct": round(len(merged) / len(union_positions) * 100, 1) if union_positions else 0.0,
    }

    if merged.empty:
        print(f"⚠️  No common patches between '{date_a}' and '{date_b}'.")
        print(f"   Date A has {len(a)} patches, Date B has {len(b)} patches.")
        print(f"   Positions only in A: {coverage['only_in_a']}")
        print(f"   Positions only in B: {coverage['only_in_b']}")
        print(f"   → Try using --composite mode to fill cloud gaps.")

        # Return empty but valid structures
        empty_df = pd.DataFrame(columns=["row", "col", "distance"])
        empty_matrix = np.array([[np.nan]])
        empty_status = np.array([[2]], dtype=np.uint8)
        return empty_df, empty_matrix, empty_status, coverage

    # Compute distances ONLY for common_valid
    distances = np.full(len(merged), np.nan, dtype=np.float32)
    valid_mask = merged["common_valid"].to_numpy()
    vec_a = np.stack(merged["embedding_a"].to_list())
    vec_b = np.stack(merged["embedding_b"].to_list())

    if valid_mask.any():
        vec_a_valid = vec_a[valid_mask]
        vec_b_valid = vec_b[valid_mask]

        if metric == "cosine":
            norm_a = vec_a_valid / (np.linalg.norm(vec_a_valid, axis=1, keepdims=True) + 1e-8)
            norm_b = vec_b_valid / (np.linalg.norm(vec_b_valid, axis=1, keepdims=True) + 1e-8)
            dist_vals = (1.0 - np.sum(norm_a * norm_b, axis=1)).astype(np.float32)
        else:
            dist_vals = np.linalg.norm(vec_a_valid - vec_b_valid, axis=1).astype(np.float32)
        distances[valid_mask] = dist_vals

    merged["distance"] = distances
    
    # Status: 0=NO_CHANGE, 1=CHANGE, 2=UNKNOWN
    statuses = np.full(len(merged), 2, dtype=np.uint8) # default unknown
    if valid_mask.any():
        statuses[valid_mask] = np.where(distances[valid_mask] > CHANGE_THRESHOLD, 1, 0)
    merged["status"] = statuses

    # Build spatial grids
    max_row = max(r for r, _ in union_positions) if union_positions else 0
    max_col = max(c for _, c in union_positions) if union_positions else 0

    dist_matrix = np.full((max_row + 1, max_col + 1), np.nan, dtype=np.float32)
    dist_matrix[merged["row"].to_numpy(), merged["col"].to_numpy()] = distances

    status_matrix = np.full((max_row + 1, max_col + 1), 2, dtype=np.uint8) # 2=UNKNOWN for holes
    status_matrix[merged["row"].to_numpy(), merged["col"].to_numpy()] = statuses

    long_df = merged[["row", "col", "valid_ratio_a", "valid_ratio_b", "common_valid", "distance", "status"]].sort_values(["row", "col"]).reset_index(drop=True)

    print(f"\n📊 Comparison: '{date_a}' vs '{date_b}'")
    print(f"   Date 1 valid patches:  {np.sum(merged['valid_ratio_a'] >= MIN_COMMON_VALID_RATIO)}")
    print(f"   Date 2 valid patches:  {np.sum(merged['valid_ratio_b'] >= MIN_COMMON_VALID_RATIO)}")
    print(f"   Common valid patches:  {coverage['common_valid_positions']}/{coverage['total_unique_positions']}")
    print(f"   Unknown patches:       {coverage['unknown_positions']}")
    print(f"   Matched patches (any): {coverage['matched_positions']}/{coverage['total_unique_positions']}")
    
    if coverage["only_in_a"] > 0:
        print(f"   Only in A (dropped): {coverage['only_in_a']} patches")
    if coverage["only_in_b"] > 0:
        print(f"   Only in B (dropped): {coverage['only_in_b']} patches")

    return long_df, dist_matrix, status_matrix, coverage


def save_outputs(
    long_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    status_matrix: np.ndarray,
    date_a: str,
    date_b: str,
    coverage: dict | None = None,
    metric: str = "l2",
) -> Path:
    pair_dir = COMPARISON_DIR / f"{date_a}_vs_{date_b}"
    pair_dir.mkdir(parents=True, exist_ok=True)

    long_path = pair_dir / "distance_long.parquet"
    matrix_path = pair_dir / "distance_matrix.npy"
    status_path = pair_dir / "status_matrix.npy"
    stats_path = pair_dir / "stats.json"

    if not long_df.empty:
        long_df.to_parquet(long_path, index=False)
    np.save(matrix_path, dist_matrix)
    np.save(status_path, status_matrix)

    valid = dist_matrix[~np.isnan(dist_matrix)]
    changed_count = int(np.sum(status_matrix == 1))
    unchanged_count = int(np.sum(status_matrix == 0))
    unknown_count = int(np.sum(status_matrix == 2))
    
    stats = {
        "date_a": date_a,
        "date_b": date_b,
        "metric": metric,
        "grid_shape": list(dist_matrix.shape),
        "num_compared_patches": int(valid.size),
        "changed_patches": changed_count,
        "unchanged_patches": unchanged_count,
        "unknown_patches": unknown_count,
        "change_percentage_among_valid": (changed_count / valid.size * 100) if valid.size > 0 else 0.0,
        "change_threshold": CHANGE_THRESHOLD,
        "min_common_valid_ratio": MIN_COMMON_VALID_RATIO,
        "distance_min": float(valid.min()) if valid.size else None,
        "distance_max": float(valid.max()) if valid.size else None,
        "distance_mean": float(valid.mean()) if valid.size else None,
        "distance_std": float(valid.std()) if valid.size else None,
        "distance_median": float(np.median(valid)) if valid.size else None,
    }

    # Merge coverage stats
    if coverage:
        stats["coverage"] = coverage

    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return pair_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare two dates of patch embeddings.")
    parser.add_argument("--date-a", help="First date or window label, e.g. 2026-07-06")
    parser.add_argument("--date-b", help="Second date or window label, e.g. 2026-08-15")
    parser.add_argument("--embeddings", default=str(EMBEDDINGS_PATH),
                        help="Path to embeddings.parquet")
    parser.add_argument("--composite", action="store_true",
                        help="Use composited.parquet instead of raw embeddings")
    parser.add_argument("--metric", choices=["l2", "cosine"], default="l2",
                        help="Distance metric (default: l2)")
    parser.add_argument("--list-dates", action="store_true",
                        help="Print available dates/windows and patch counts, then exit")
    args = parser.parse_args()

    # Choose data source
    if args.composite:
        emb_path = COMPOSITED_PATH
        if not emb_path.exists():
            print("❌ composited.parquet not found. Run composite.py first:")
            print("   python data_processing/composite.py")
            return
    else:
        emb_path = Path(args.embeddings)

    df = load_embeddings(emb_path)
    available = get_available_dates(df)

    if args.list_dates:
        print("Available dates/windows:\n")
        for d in available:
            info = get_patch_coverage(df, d)
            cloud_str = f", mean cloud: {info['mean_cloud_fraction']:.1%}" if info["mean_cloud_fraction"] is not None else ""
            print(f"  {d}  →  {info['num_patches']} patches "
                  f"({info['rows']}×{info['cols']} grid{cloud_str})")
        return

    # Auto-select dates if not provided
    if not args.date_a or not args.date_b:
        if len(available) < 2:
            print(f"❌ Need at least 2 dates. Found: {available}")
            return
        args.date_a = args.date_a or available[0]
        args.date_b = args.date_b or available[-1]
        print(f"Auto-selected dates: {args.date_a} vs {args.date_b}")

    long_df, dist_matrix, status_matrix, coverage = compare_dates(df, args.date_a, args.date_b, metric=args.metric)
    out_dir = save_outputs(long_df, dist_matrix, status_matrix, args.date_a, args.date_b, coverage, metric=args.metric)

    print(f"\n✅ Output saved to: {out_dir}")
    if not long_df.empty:
        print(f"   Distance matrix shape: {dist_matrix.shape}")
        print(f"   Compared patches: {len(long_df)}")
        valid = dist_matrix[~np.isnan(dist_matrix)]
        print(f"   Distance range: {valid.min():.4f} — {valid.max():.4f} (mean: {valid.mean():.4f})")
    else:
        print("   ⚠️  No patches compared — see warnings above.")


if __name__ == "__main__":
    main()