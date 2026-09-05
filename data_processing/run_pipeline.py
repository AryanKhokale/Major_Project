"""
End-to-end pipeline:
fetch -> preprocess -> stack -> tile -> embed -> composite -> compare

Usage:
  python run_pipeline.py --step all --date-a 2026-07-06 --date-b 2026-07-20
  python run_pipeline.py --step compare --date-a 2026-07-06 --date-b 2026-07-20
  python run_pipeline.py --step composite --gap-days 14
"""

import argparse
import importlib
from pathlib import Path


def _call(module_name: str, function_candidates: list[str], **kwargs):
    mod = importlib.import_module(module_name)
    for fn_name in function_candidates:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            fn(**kwargs)
            return
    raise RuntimeError(f"{module_name}: none of {function_candidates} found")

def step_fetch(start_date: str = None, end_date: str = None, target_dates: list[str] = None):
    mod = importlib.import_module("data_processing.raw_bands")
    mod.download_bands(start_date=start_date, end_date=end_date, target_dates=target_dates)
    print("✅ fetch complete")


def step_preprocess(target_dates: list[str] = None):
    _call("data_processing.preprocessing.pipeline", ["run_preprocessing", "run", "main"], target_dates=target_dates)
    print("✅ preprocess complete")


def step_stack(target_dates: list[str] = None):
    _call("data_processing.stack_band", ["run_stacking", "stack_all_dates", "run", "main"], target_dates=target_dates)
    print("✅ stack complete")


def step_tile(target_dates: list[str] = None):
    _call("data_processing.tile_patches", ["run_tiling", "tile_all_dates", "run", "main"], target_dates=target_dates)
    print("✅ tile complete")


def step_embed(target_dates: list[str] = None):
    import sys
    from pathlib import Path

    prithvi_dir = str(Path(__file__).resolve().parent.parent / "Prithvi")
    if prithvi_dir not in sys.path:
        sys.path.insert(0, prithvi_dir)
    import extract_patch_embedding as embed_mod

    embed_mod.run_embeddings(target_dates=target_dates)
    print("✅ embeddings complete")


def step_composite(gap_days: int = 14):
    from data_processing.composite import run_compositing
    run_compositing(gap_days=gap_days)
    print("✅ composite complete")


def step_compare(date_a: str | None, date_b: str | None, embeddings_path: str | None, use_composite: bool = False):
    import comparison as cmp

    # Use composited embeddings if available and requested
    if use_composite and not embeddings_path:
        if cmp.COMPOSITED_PATH.exists():
            embeddings_path = str(cmp.COMPOSITED_PATH)
            print("Using composited embeddings for cloud-resilient comparison")
        else:
            print("⚠️  composited.parquet not found, falling back to raw embeddings")

    df = cmp.load_embeddings(Path(embeddings_path) if embeddings_path else cmp.EMBEDDINGS_PATH)
    dates = cmp.get_available_dates(df)

    if len(dates) < 2:
        raise ValueError(f"Need at least 2 dates in embeddings. Found: {dates}")

    if not date_a:
        date_a = dates[0]
    if not date_b:
        date_b = dates[-1]

    long_df, dist_matrix, status_matrix, coverage = cmp.compare_dates(df, date_a, date_b)
    out_dir = cmp.save_outputs(long_df, dist_matrix, status_matrix, date_a, date_b, coverage)

    print(f"✅ comparison complete: {out_dir}")
    print(f"   compared patches: {len(long_df)}")
    print(f"   coverage: {coverage['coverage_pct']}%")
    print(f"   matrix shape: {dist_matrix.shape}")


def main():
    parser = argparse.ArgumentParser(description="Tanot processing pipeline")
    parser.add_argument(
        "--step",
        default="all",
        choices=["all", "fetch", "preprocess", "stack", "tile", "embed", "composite", "compare"],
    )
    parser.add_argument("--date-a", default=None, help="First date for compare step")
    parser.add_argument("--date-b", default=None, help="Second date for compare step")
    parser.add_argument("--start-date", default=None, help="Start date for fetch step (e.g. 2026-05-01)")
    parser.add_argument("--end-date", default=None, help="End date for fetch step (e.g. 2026-05-31)")
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--gap-days", type=int, default=14,
                        help="Max gap (days) for auto-grouping dates in compositing")
    parser.add_argument("--dates", nargs="+", default=None, help="Specific dates to process (e.g. 2026-05-22 2026-08-10)")
    parser.add_argument("--use-composite", action="store_true",
                        help="Use composited embeddings for comparison")
    args = parser.parse_args()

    if args.step in ("all", "fetch"):
        step_fetch(args.start_date, args.end_date, target_dates=args.dates)
    if args.step in ("all", "preprocess"):
        step_preprocess(target_dates=args.dates)
    if args.step in ("all", "stack"):
        step_stack(target_dates=args.dates)
    if args.step in ("all", "tile"):
        step_tile(target_dates=args.dates)
    if args.step in ("all", "embed"):
        step_embed(target_dates=args.dates)
    if args.step in ("all", "composite"):
        step_composite(gap_days=args.gap_days)
    if args.step in ("all", "compare"):
        use_comp = args.use_composite or args.step == "all"
        step_compare(args.date_a, args.date_b, args.embeddings, use_composite=use_comp)

    print("🎯 done")


if __name__ == "__main__":
    main()