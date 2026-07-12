"""
Tanot Sentinel-2 pipeline: download L2A bands -> preprocess -> optional cleanup.

Usage:
  python run_pipeline.py --step all
  python run_pipeline.py --step download
  python run_pipeline.py --step preprocess
  python run_pipeline.py --step cleanup
"""

import argparse
import sys

from cdse_auth import CDSEAuth
from preprocessing.cleanup import cleanup_raw, validate_preprocessed
from preprocessing.pipeline import run_preprocessing
from raw_bands import download_bands


def test_auth():
    auth = CDSEAuth()
    token = auth.get_token()
    if not token:
        raise RuntimeError("Failed to obtain CDSE access token")
    print("CDSE authentication successful")


def main():
    parser = argparse.ArgumentParser(description="Tanot Sentinel-2 processing pipeline")
    parser.add_argument(
        "--step",
        choices=["auth", "download", "preprocess", "cleanup", "all"],
        default="all",
        help="Pipeline step to run",
    )
    parser.add_argument(
        "--force-cleanup",
        action="store_true",
        help="Delete raw folders even if validation fails",
    )
    args = parser.parse_args()

    try:
        if args.step in ("auth", "download", "all"):
            test_auth()

        if args.step in ("download", "all"):
            print("\n=== Step 1: Download L2A bands ===")
            download_bands()

        if args.step in ("preprocess", "all"):
            print("\n=== Step 2: Preprocess bands ===")
            count = run_preprocessing()
            if count == 0:
                print("No data preprocessed.")
                if args.step == "all":
                    sys.exit(1)

        if args.step in ("cleanup", "all"):
            print("\n=== Step 3: Validate and cleanup ===")
            ok, message = validate_preprocessed()
            print(message)
            if ok or args.force_cleanup:
                removed, _ = cleanup_raw(force=args.force_cleanup)
                if removed:
                    print("Removed:")
                    for path in removed:
                        print(f"  - {path}")
                else:
                    print("Nothing to remove")
            else:
                print("Cleanup skipped")
                sys.exit(1)

        print("\nPipeline finished successfully")

    except ValueError as exc:
        print(f"\nSetup error: {exc}")
        print("Create a .env file from .env.example with your CDSE credentials.")
        sys.exit(1)
    except Exception as exc:
        print(f"\nPipeline failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
