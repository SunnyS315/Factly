
"""
FACTLY 2.0
Phase 5: Sifting Truth From Spectacle
Hindi dataset image integrity audit

Default execution: 30 unique image URLs only.

Outputs:
- summary.json
- image_download_manifest.csv
- record_image_manifest.csv
- exact_pixel_duplicate_groups.csv
- manual_review_sample.csv
"""

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DEFAULT = (
    PROJECT_ROOT
    / "reports"
    / "sifting_truth_hindi_image_audit"
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024

URL_PATTERN = re.compile(
    r"https?://[^\s\"'<>]+",
    re.IGNORECASE
)

IMAGE_COLUMN_HINTS = [
    "image_url",
    "image_link",
    "image",
    "img_url",
    "image_path",
    "photo_url",
    "picture",
    "url"
]


def load_dataset(csv_path):
    """Load CSV using common encodings."""

    encodings = ["utf-8-sig", "utf-8", "cp1252"]

    for encoding in encodings:
        try:
            df = pd.read_csv(
                csv_path,
                encoding=encoding,
                low_memory=False
            )
            print(f"[INFO] Loaded CSV using {encoding}")
            return df

        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to decode dataset CSV.")


def discover_csv(explicit_path=None):

    if explicit_path:
        path = Path(explicit_path)

        if not path.exists():
            raise FileNotFoundError(path)

        return path

    candidates = list(
        (PROJECT_ROOT / "datasets" / "raw").rglob("DATASET.csv")
    )

    if len(candidates) == 0:
        raise FileNotFoundError(
            "DATASET.csv not found under datasets/raw. "
            "Supply --csv explicitly."
        )

    if len(candidates) > 1:
        raise RuntimeError(
            "Multiple DATASET.csv files found:\n"
            + "\n".join(str(p) for p in candidates)
            + "\nSpecify the correct file using --csv."
        )

    return candidates[0]


def find_image_column(df):

    normalized = {
        col: re.sub(r"[^a-z0-9]", "", str(col).lower())
        for col in df.columns
    }

    # First preference: recognizable image URL fields.
    for hint in IMAGE_COLUMN_HINTS:
        for col, name in normalized.items():
            if name == re.sub(r"[^a-z0-9]", "", hint):
                values = df[col].dropna().astype(str)

                if values.str.contains(
                    r"https?://", case=False, regex=True
                ).any():
                    return col

    # Fallback: calculate URL density in object columns.
    scores = {}

    for col in df.select_dtypes(include="object").columns:
        values = df[col].dropna().astype(str)

        if len(values) == 0:
            continue

        score = values.str.contains(
            r"https?://", case=False, regex=True
        ).mean()

        if score > 0:
            scores[col] = score

    if not scores:
        raise ValueError("Could not identify an image URL column.")

    best = max(scores, key=scores.get)

    print("[INFO] Automatically selected URL column:", best)
    print("[INFO] URL density:", round(scores[best], 4))

    return best


def clean_url(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() in ("", "nan", "none", "null"):
        return None

    match = URL_PATTERN.search(value)

    if not match:
        return None

    url = match.group(0).rstrip(".,);]")

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return None

    if not parsed.netloc:
        return None

    return url


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def pixel_hash(image):
    """Hash decoded RGB pixels, independent of file encoding."""

    normalized = image.convert("RGB")

    payload = (
        str(normalized.size).encode("utf-8")
        + normalized.tobytes()
    )

    return sha256_bytes(payload)


def download_and_validate(session, url, save_path):

    result = {
        "url": url,
        "status": "FAILED",
        "http_status": None,
        "content_type": None,
        "file_size_bytes": None,
        "format": None,
        "width": None,
        "height": None,
        "file_sha256": None,
        "pixel_sha256": None,
        "error": None
    }

    try:

        response = session.get(
            url,
            timeout=(10, 25),
            stream=True,
            headers={
                "User-Agent": "FACTLY-Research-Audit/1.0"
            }
        )

        result["http_status"] = response.status_code

        result["content_type"] = response.headers.get(
            "Content-Type", ""
        )

        response.raise_for_status()

        content = bytearray()

        for chunk in response.iter_content(65536):

            if not chunk:
                continue

            content.extend(chunk)

            if len(content) > MAX_IMAGE_BYTES:
                raise ValueError("Image exceeds 20 MB limit.")

        if not content:
            raise ValueError("Empty response.")

        raw = bytes(content)

        result["file_size_bytes"] = len(raw)
        result["file_sha256"] = sha256_bytes(raw)

        # Validate actual image content, not just HTTP headers.
        from io import BytesIO

        with Image.open(BytesIO(raw)) as img:
            img.verify()

        with Image.open(BytesIO(raw)) as img:

            img.load()

            result["format"] = img.format
            result["width"] = img.width
            result["height"] = img.height
            result["pixel_sha256"] = pixel_hash(img)

        save_path.write_bytes(raw)

        result["status"] = "VALID"

    except (
        requests.RequestException,
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as exc:

        result["error"] = str(exc)[:500]

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=str,
        default=None
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DEFAULT)
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.5
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive.")

    csv_path = discover_csv(args.csv)

    output_dir = Path(args.output_dir)
    image_dir = output_dir / "downloaded_images"

    image_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1] Loading dataset:", csv_path)

    df = load_dataset(csv_path)

    print("[INFO] Records:", len(df))

    print("\n[2] Identifying image URL column")

    image_col = find_image_column(df)

    print("[INFO] Image column:", image_col)

    df["_audit_url"] = df[image_col].apply(clean_url)

    valid_records = df[df["_audit_url"].notna()].copy()

    unique_urls = valid_records["_audit_url"].drop_duplicates()

    selected_urls = unique_urls.head(args.limit).tolist()

    print("\n[3] URL inventory")
    print("Records with URLs:", len(valid_records))
    print("Unique URLs:", len(unique_urls))
    print("Pilot URLs:", len(selected_urls))

    url_results = {}

    session = requests.Session()

    print("\n[4] Downloading and validating pilot images")

    for index, url in enumerate(selected_urls, start=1):

        filename = f"image_{index:04d}.img"

        save_path = image_dir / filename

        print(f"[{index}/{len(selected_urls)}] {url[:100]}")

        result = download_and_validate(
            session,
            url,
            save_path
        )

        result["image_id"] = filename

        if result["status"] != "VALID" and save_path.exists():
            save_path.unlink()

        url_results[url] = result

        print(
            "   ",
            result["status"],
            result["width"],
            "x",
            result["height"],
            result["error"] or ""
        )

        if args.delay:
            time.sleep(args.delay)

    # Map URL-level results back to all dataset records.
    record_rows = []

    for index, row in df.iterrows():

        url = row["_audit_url"]

        if url in url_results:

            result = url_results[url]

            record_rows.append({
                "dataset_index": index,
                "image_url": url,
                "audit_status": result["status"],
                "image_id": result["image_id"],
                "width": result["width"],
                "height": result["height"],
                "pixel_sha256": result["pixel_sha256"]
            })

        elif url:

            record_rows.append({
                "dataset_index": index,
                "image_url": url,
                "audit_status": "NOT_IN_PILOT",
                "image_id": None,
                "width": None,
                "height": None,
                "pixel_sha256": None
            })

        else:

            record_rows.append({
                "dataset_index": index,
                "image_url": None,
                "audit_status": "MISSING_URL",
                "image_id": None,
                "width": None,
                "height": None,
                "pixel_sha256": None
            })

    record_manifest = pd.DataFrame(record_rows)

    image_manifest = pd.DataFrame(
        url_results.values()
    )

    # Find exact duplicates using decoded RGB pixels.
    duplicate_groups = defaultdict(list)

    for result in url_results.values():

        pixel_hash_value = result["pixel_sha256"]

        if pixel_hash_value:
            duplicate_groups[pixel_hash_value].append(
                result["image_id"]
            )

    duplicate_rows = []

    for hash_value, image_ids in duplicate_groups.items():

        if len(image_ids) > 1:

            duplicate_rows.append({
                "pixel_sha256": hash_value,
                "duplicate_count": len(image_ids),
                "image_ids": ";".join(image_ids)
            })

    duplicates_df = pd.DataFrame(
        duplicate_rows,
        columns=[
            "pixel_sha256",
            "duplicate_count",
            "image_ids"
        ]
    )

    # Stratified manual review sample.
    review_df = record_manifest[
        record_manifest["audit_status"] == "VALID"
    ].copy()

    if not review_df.empty:

        review_df = review_df.sample(
            n=min(10, len(review_df)),
            random_state=42
        )

        review_df["manual_status"] = "PENDING"
        review_df["relevance_notes"] = ""

    # Save results.
    image_manifest.to_csv(
        output_dir / "image_download_manifest.csv",
        index=False
    )

    record_manifest.to_csv(
        output_dir / "record_image_manifest.csv",
        index=False
    )

    duplicates_df.to_csv(
        output_dir / "exact_pixel_duplicate_groups.csv",
        index=False
    )

    review_df.to_csv(
        output_dir / "manual_review_sample.csv",
        index=False
    )

    valid_count = sum(
        r["status"] == "VALID"
        for r in url_results.values()
    )

    failed_count = len(url_results) - valid_count

    summary = {
        "dataset_path": str(csv_path),
        "total_records": len(df),
        "image_url_column": str(image_col),
        "records_with_urls": len(valid_records),
        "unique_image_urls": len(unique_urls),
        "pilot_limit": args.limit,
        "pilot_urls_attempted": len(selected_urls),
        "valid_images": valid_count,
        "failed_images": failed_count,
        "exact_pixel_duplicate_groups": len(duplicates_df),
        "audit_scope": "PILOT_ONLY",
        "full_dataset_audit_completed": False
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== AUDIT SUMMARY ==========")

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    print("\n[COMPLETE] Outputs saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()
