import json
import shutil
from pathlib import Path

from data_processing.config import LEGACY_PREVIEW_DIR, PREPROCESSED_DIR, RAW_DIR


def validate_preprocessed(raw_dir=RAW_DIR, output_dir=PREPROCESSED_DIR):
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    if not output_dir.exists():
        return False, "Preprocessed output directory does not exist"

    date_dirs = [
        p for p in output_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    if not date_dirs:
        return False, "No preprocessed date folders found"

    required_outputs = {"B04_clean.tif", "B08_clean.tif", "NDVI.tif", "cloud_mask.tif"}

    for date_dir in date_dirs:
        files = {p.name for p in date_dir.iterdir() if p.is_file()}
        missing = required_outputs - files
        if missing:
            return False, f"{date_dir.name} missing: {', '.join(sorted(missing))}"

        for fname in required_outputs:
            path = date_dir / fname
            if path.stat().st_size < 1024:
                return False, f"{path} is too small"

    manifest = raw_dir / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        raw_dates = {item["date"] for item in data.get("items", [])}
        out_dates = {p.name for p in date_dirs}
        if raw_dates and not out_dates.intersection(raw_dates):
            return False, "Preprocessed dates do not match downloaded data"

    return True, f"Validated {len(date_dirs)} preprocessed date folder(s)"


def cleanup_raw(raw_dir=RAW_DIR, legacy_dir=LEGACY_PREVIEW_DIR, force=False):
    raw_dir = Path(raw_dir)
    legacy_dir = Path(legacy_dir)

    ok, message = validate_preprocessed(raw_dir=raw_dir)
    if not ok and not force:
        raise RuntimeError(f"Cleanup blocked: {message}")

    removed = []
    for folder in (raw_dir, legacy_dir):
        if folder.exists():
            shutil.rmtree(folder)
            removed.append(str(folder))

    return removed, message
