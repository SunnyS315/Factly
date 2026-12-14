"""Validate MMM-TREND metadata against its downloaded image archive.

This is an audit only: it never edits the workbook, renames images, changes
labels, or trains a model.

PowerShell example:
  python scripts/audit_mmm_trend.py --metadata datasets/raw/mmm_trend/repository/data/complete_dataset_v1.2.xlsx --images-dir datasets/raw/mmm_trend/images --output-dir reports/mmm_trend

Optional checks: --verify-images and --hash-duplicates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CANDIDATE_COLUMNS = [f"Image {i} ID" for i in range(1, 11)]
BEST_MATCH_COLUMNS = ["Best Match Image (BLIP)", "Best Match Image (CLIP)"]
REQUIRED_COLUMNS = ["File", "Title", "Language", "Authenticity"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def clean_id(value) -> str | None:
    """Return a comparable image ID, handling blank cells and numeric IDs."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "-"}:
        return None
    return Path(text.replace("\\", "/")).name


def canonical_id(value: str) -> str:
    return Path(value).stem.casefold()


def find_matches(image_id: str, index: dict[str, list[Path]]) -> list[Path]:
    keys = {image_id.casefold(), canonical_id(image_id)}
    found = {}
    for key in keys:
        for path in index.get(key, []):
            found[str(path.resolve())] = path
    return sorted(found.values())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit MMM-TREND image availability and metadata alignment.")
    parser.add_argument("--metadata", required=True, type=Path, help="complete_dataset_v1.2.xlsx")
    parser.add_argument("--images-dir", required=True, type=Path, help="Extracted image directory")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/mmm_trend"))
    parser.add_argument("--sheet", default="Complete-Dataset")
    parser.add_argument("--verify-images", action="store_true", help="Decode-check every image using Pillow")
    parser.add_argument("--hash-duplicates", action="store_true", help="Find byte-identical images using SHA-256")
    args = parser.parse_args()

    if not args.metadata.is_file():
        parser.error(f"Workbook not found: {args.metadata}")
    if not args.images_dir.is_dir():
        parser.error(f"Image directory not found: {args.images_dir}")

    try:
        df = pd.read_excel(args.metadata, sheet_name=args.sheet, engine="openpyxl")
    except ValueError as exc:
        raise SystemExit(f"Cannot read sheet '{args.sheet}': {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    missing_candidates = [c for c in CANDIDATE_COLUMNS if c not in df.columns]
    if missing_required or missing_candidates:
        raise SystemExit(
            "Workbook schema mismatch; no automatic guessing performed. "
            f"Missing required columns={missing_required}; missing candidate columns={missing_candidates}"
        )

    images = sorted(p for p in args.images_dir.rglob("*")
                    if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS)
    image_index: dict[str, list[Path]] = defaultdict(list)
    for path in images:
        image_index[path.name.casefold()].append(path)
        image_index[path.stem.casefold()].append(path)

    ref_counts: Counter[str] = Counter()
    ids_by_row: list[set[str]] = []
    for _, row in df.iterrows():
        row_ids = {v for c in CANDIDATE_COLUMNS if (v := clean_id(row[c])) is not None}
        ids_by_row.append(row_ids)
        ref_counts.update(clean_id(row[c]) for c in CANDIDATE_COLUMNS if clean_id(row[c]) is not None)

    match_map = {image_id: find_matches(image_id, image_index) for image_id in ref_counts}
    matched_ids = {image_id for image_id, paths in match_map.items() if paths}
    missing_ids = set(ref_counts) - matched_ids
    reference_total = sum(ref_counts.values())
    matched_reference_total = sum(ref_counts[k] for k in matched_ids)
    rows_with_candidates = sum(bool(ids) for ids in ids_by_row)
    rows_with_local_image = sum(any(match_map.get(i) for i in ids) for ids in ids_by_row)

    labels = df["Authenticity"].fillna("<MISSING>").astype(str).str.strip()
    label_counts = {str(k): int(v) for k, v in labels.value_counts(dropna=False).items()}
    unknown_labels = int((~labels.str.casefold().isin({"real", "fake"})).sum())

    record_ids = df["File"].map(clean_id)
    duplicate_record_ids = record_ids[record_ids.notna() & record_ids.duplicated(keep=False)].astype(str).tolist()

    best_matches = {}
    for col in BEST_MATCH_COLUMNS:
        if col not in df.columns:
            continue
        present = matched = absent_from_candidates = 0
        for row_no, value in enumerate(df[col].tolist()):
            best_id = clean_id(value)
            if not best_id:
                continue
            present += 1
            if find_matches(best_id, image_index):
                matched += 1
            row_canonical = {canonical_id(v) for v in ids_by_row[row_no]}
            if canonical_id(best_id) not in row_canonical:
                absent_from_candidates += 1
        best_matches[col] = {
            "non_empty_rows": present,
            "matched_to_local_file": matched,
            "missing_local_file": present - matched,
            "not_listed_among_same_row_candidates": absent_from_candidates,
        }

    dates = {"column_present": "dates" in df.columns}
    if "dates" in df.columns:
        parsed = pd.to_datetime(df["dates"], dayfirst=True, errors="coerce")
        valid = parsed.dropna()
        dates.update({
            "valid_rows": int(len(valid)),
            "invalid_or_missing_rows": int(parsed.isna().sum()),
            "minimum": valid.min().date().isoformat() if len(valid) else None,
            "maximum": valid.max().date().isoformat() if len(valid) else None,
        })

    collisions = {
        image_id: [str(p) for p in paths]
        for image_id, paths in match_map.items() if len(paths) > 1
    }
    report = {
        "dataset": "MMM-TREND",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata_workbook": str(args.metadata.resolve()),
        "sheet": args.sheet,
        "images_directory": str(args.images_dir.resolve()),
        "records": int(len(df)),
        "columns": list(df.columns),
        "missing_required_columns": missing_required,
        "missing_candidate_columns": missing_candidates,
        "labels": {"counts": label_counts, "unknown_or_missing_rows": unknown_labels},
        "record_ids": {
            "unique_non_missing": int(record_ids.dropna().nunique()),
            "duplicate_occurrence_count": len(duplicate_record_ids),
            "duplicate_examples": duplicate_record_ids[:100],
        },
        "images": {
            "local_image_file_count": len(images),
            "candidate_reference_count": int(reference_total),
            "unique_candidate_ids": int(len(ref_counts)),
            "matched_unique_candidate_ids": int(len(matched_ids)),
            "missing_unique_candidate_ids": int(len(missing_ids)),
            "matched_candidate_references": int(matched_reference_total),
            "missing_candidate_references": int(reference_total - matched_reference_total),
            "reference_match_rate": matched_reference_total / reference_total if reference_total else None,
            "record_coverage_count": int(rows_with_local_image),
            "record_coverage_rate": rows_with_local_image / len(df) if len(df) else None,
            "records_with_candidate_ids": int(rows_with_candidates),
            "records_without_candidate_ids": int(len(df) - rows_with_candidates),
            "records_with_candidates_but_no_local_image": int(rows_with_candidates - rows_with_local_image),
            "candidate_ids_per_record": {
                "minimum": min(map(len, ids_by_row), default=0),
                "maximum": max(map(len, ids_by_row), default=0),
                "mean": sum(map(len, ids_by_row)) / len(ids_by_row) if ids_by_row else 0,
                "records_over_10": int(sum(len(ids) > 10 for ids in ids_by_row)),
            },
            "missing_ids": [{"id": k, "reference_count": int(ref_counts[k])} for k in sorted(missing_ids)],
            "filename_collisions": collisions,
        },
        "best_match_fields": best_matches,
        "dates": dates,
        "image_integrity": None,
        "byte_identical_duplicates": None,
        "warnings": [],
    }

    if not images:
        report["warnings"].append("No supported image files found under --images-dir.")
    if unknown_labels:
        report["warnings"].append("Authenticity has missing or non-Real/Fake values; inspect label counts before training.")
    if rows_with_candidates and not rows_with_local_image:
        report["warnings"].append("Candidate image IDs exist, but no row matched a local image file.")

    if args.verify_images:
        try:
            from PIL import Image
        except ImportError as exc:
            raise SystemExit("Install Pillow to use --verify-images: pip install Pillow") from exc
        corrupt = []
        for path in images:
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:
                corrupt.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
        report["image_integrity"] = {
            "checked": len(images), "valid": len(images) - len(corrupt),
            "corrupt_count": len(corrupt), "corrupt_files": corrupt,
        }

    if args.hash_duplicates:
        hashes: dict[str, list[str]] = defaultdict(list)
        for path in images:
            hashes[sha256(path)].append(str(path))
        groups = [paths for paths in hashes.values() if len(paths) > 1]
        report["byte_identical_duplicates"] = {
            "files_hashed": len(images), "duplicate_groups": len(groups), "groups": groups,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "mmm_trend_audit.json"
    csv_path = args.output_dir / "mmm_trend_image_id_audit.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = [{
        "image_id": image_id,
        "metadata_reference_count": int(ref_counts[image_id]),
        "local_file_match_count": len(match_map[image_id]),
        "matched": bool(match_map[image_id]),
        "local_paths": " | ".join(str(p) for p in match_map[image_id]),
    } for image_id in sorted(ref_counts)]
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("MMM-TREND AUDIT COMPLETE")
    print(f"Records: {len(df):,}")
    print(f"Image files: {len(images):,}")
    print(f"Candidate references: {reference_total:,}")
    print(f"Unique candidate IDs: {len(ref_counts):,}")
    print(f"Reference match rate: {report['images']['reference_match_rate']}")
    print(f"Records with at least one local candidate image: {rows_with_local_image:,}/{len(df):,}")
    print(f"JSON report: {json_path}")
    print(f"Image-ID audit: {csv_path}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
