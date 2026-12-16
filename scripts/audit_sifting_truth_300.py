
from pathlib import Path
from urllib.parse import urlparse
from collections import defaultdict
import hashlib
import json
import time

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from io import BytesIO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "datasets" / "external" / "sifting_truth" / "DATASET.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "sifting_truth_300_image_audit"
)

IMAGE_DIR = OUTPUT_DIR / "downloaded_images"

SAMPLE_SIZE = 300
MIN_PER_STRATUM = 20
RANDOM_SEED = 42
MAX_IMAGE_BYTES = 20 * 1024 * 1024

TIMEOUT = (10, 25)


# ============================================================
# HELPERS
# ============================================================

def get_publisher(url):
    if pd.isna(url):
        return "MISSING"

    host = urlparse(str(url)).netloc.lower()

    if not host:
        return "INVALID"

    return host.removeprefix("www.")


def clean_url(url):
    if pd.isna(url):
        return None

    value = str(url).strip()

    if not value.startswith(("http://", "https://")):
        return None

    return value


def allocate_sample_sizes(group_sizes, target, minimum):
    """
    Allocate at least `minimum` records per populated group,
    where possible. Distribute the remainder proportionally
    to remaining group capacity.
    """

    allocations = {
        group: min(minimum, size)
        for group, size in group_sizes.items()
    }

    remaining = target - sum(allocations.values())

    while remaining > 0:
        capacities = {
            group: group_sizes[group] - allocations[group]
            for group in group_sizes
            if group_sizes[group] > allocations[group]
        }

        if not capacities:
            break

        total_capacity = sum(capacities.values())

        quotas = {
            group: remaining * capacity / total_capacity
            for group, capacity in capacities.items()
        }

        additions = {
            group: min(capacities[group], int(quota))
            for group, quota in quotas.items()
        }

        added = sum(additions.values())

        for group, count in additions.items():
            allocations[group] += count

        remaining -= added

        if remaining <= 0:
            break

        # Largest remainder allocation
        ranked = sorted(
            capacities,
            key=lambda group: (
                quotas[group] - int(quotas[group]),
                capacities[group]
            ),
            reverse=True
        )

        for group in ranked:
            if remaining <= 0:
                break

            if allocations[group] < group_sizes[group]:
                allocations[group] += 1
                remaining -= 1

        if added == 0 and not ranked:
            break

    return allocations


def pixel_hash(image):
    rgb = image.convert("RGB")
    payload = (
        str(rgb.size).encode("utf-8")
        + rgb.tobytes()
    )
    return hashlib.sha256(payload).hexdigest()


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Loading dataset")

    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

    required = [
        "Article_url",
        "Image_link",
        "Results",
        "Title",
        "News_description"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("Records:", len(df))

    # --------------------------------------------------------
    # Publisher and URL preparation
    # --------------------------------------------------------

    print("\n[2] Preparing publisher and image information")

    df["publisher_domain"] = df["Article_url"].apply(get_publisher)
    df["clean_image_url"] = df["Image_link"].apply(clean_url)

    valid_url_records = df.dropna(
        subset=["clean_image_url"]
    ).copy()

    # One record per unique image URL.
    unique_records = valid_url_records.drop_duplicates(
        subset=["clean_image_url"],
        keep="first"
    ).copy()

    print("Records with valid URL format:", len(valid_url_records))
    print("Unique image URLs:", len(unique_records))

    # --------------------------------------------------------
    # Stratified sample
    # --------------------------------------------------------

    print("\n[3] Creating publisher-label strata")

    unique_records["stratum"] = (
        unique_records["publisher_domain"].astype(str)
        + " | "
        + unique_records["Results"].astype(str)
    )

    group_sizes = (
        unique_records["stratum"]
        .value_counts()
        .to_dict()
    )

    print("\nAvailable strata:")
    for group, count in sorted(group_sizes.items()):
        print(f"{group}: {count}")

    target = min(SAMPLE_SIZE, len(unique_records))

    allocations = allocate_sample_sizes(
        group_sizes,
        target,
        MIN_PER_STRATUM
    )

    sampled_parts = []

    for group, count in allocations.items():

        group_df = unique_records[
            unique_records["stratum"] == group
        ]

        if count > 0:
            sampled_parts.append(
                group_df.sample(
                    n=count,
                    random_state=RANDOM_SEED
                )
            )

    sample = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    sample = sample.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    sample.to_csv(
        OUTPUT_DIR / "selected_300_sample.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSample size:", len(sample))

    print("\nActual sample distribution:")
    print(
        pd.crosstab(
            sample["publisher_domain"],
            sample["Results"],
            margins=True
        )
    )

    # --------------------------------------------------------
    # Download and validate
    # --------------------------------------------------------

    print("\n[4] Downloading and validating selected images")

    session = requests.Session()

    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; ResearchAudit/1.0)"
    })

    results = []
    pixel_groups = defaultdict(list)

    for index, row in sample.iterrows():

        url = row["clean_image_url"]

        url_hash = hashlib.sha256(
            url.encode("utf-8")
        ).hexdigest()

        image_path = IMAGE_DIR / f"{url_hash}.jpg"

        result = {
            "sample_index": index,
            "publisher": row["publisher_domain"],
            "label": row["Results"],
            "image_url": url,
            "status": "FAILED",
            "http_status": None,
            "content_type": None,
            "file_size_bytes": None,
            "width": None,
            "height": None,
            "pixel_hash": None,
            "error": None
        }

        try:

            response = session.get(
                url,
                timeout=TIMEOUT,
                stream=True
            )

            result["http_status"] = response.status_code
            response.raise_for_status()

            result["content_type"] = response.headers.get(
                "Content-Type", ""
            )

            content = bytearray()

            for chunk in response.iter_content(65536):

                if not chunk:
                    continue

                content.extend(chunk)

                if len(content) > MAX_IMAGE_BYTES:
                    raise ValueError("Image exceeds 20 MB limit")

            response.close()

            result["file_size_bytes"] = len(content)

            with Image.open(BytesIO(content)) as image:

                image.load()

                width, height = image.size

                result["width"] = width
                result["height"] = height

                digest = pixel_hash(image)

                result["pixel_hash"] = digest

                image.convert("RGB").save(
                    image_path,
                    format="JPEG",
                    quality=95
                )

                pixel_groups[digest].append({
                    "sample_index": index,
                    "publisher": row["publisher_domain"],
                    "label": row["Results"],
                    "image_url": url
                })

            result["status"] = "VALID"

        except (
            requests.RequestException,
            UnidentifiedImageError,
            OSError,
            ValueError
        ) as error:

            result["error"] = str(error)

        results.append(result)

        print(
            f"[{index + 1}/{len(sample)}] "
            f"{result['status']} "
            f"{result['width']}x{result['height']} "
            f"{result['error'] or ''}"
        )

        # Small pause to avoid sending requests too rapidly.
        time.sleep(0.15)

    # --------------------------------------------------------
    # Save manifests
    # --------------------------------------------------------

    print("\n[5] Saving audit outputs")

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "image_download_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Include article metadata alongside each image result.
    record_manifest = sample[
        [
            "publisher_domain",
            "Results",
            "Title",
            "Article_url",
            "News_description",
            "clean_image_url"
        ]
    ].copy()

    record_manifest = record_manifest.merge(
        result_df[
            [
                "image_url",
                "status",
                "width",
                "height",
                "file_size_bytes",
                "pixel_hash",
                "error"
            ]
        ],
        left_on="clean_image_url",
        right_on="image_url",
        how="left"
    )

    record_manifest.to_csv(
        OUTPUT_DIR / "record_image_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Exact pixel duplicate groups
    duplicate_groups = []

    for digest, entries in pixel_groups.items():

        if len(entries) > 1:

            duplicate_groups.append({
                "pixel_hash": digest,
                "duplicate_count": len(entries),
                "entries": json.dumps(
                    entries,
                    ensure_ascii=False
                )
            })

    pd.DataFrame(duplicate_groups).to_csv(
        OUTPUT_DIR / "exact_pixel_duplicate_groups.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    valid_count = int(
        (result_df["status"] == "VALID").sum()
    )

    failed_count = len(result_df) - valid_count

    summary = {
        "dataset_path": str(CSV_PATH),
        "total_dataset_records": len(df),
        "unique_image_urls": len(unique_records),
        "sample_size": len(sample),
        "random_seed": RANDOM_SEED,
        "minimum_per_stratum": MIN_PER_STRATUM,
        "publisher_label_allocations": allocations,
        "sample_valid_images": valid_count,
        "sample_failed_images": failed_count,
        "sample_success_rate": (
            round(valid_count / len(sample), 4)
            if len(sample) else None
        ),
        "exact_pixel_duplicate_groups": len(duplicate_groups),
        "audit_scope": "STRATIFIED_300_IMAGE_SAMPLE",
        "full_dataset_audit_completed": False
    }

    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=4))

    print("\nOutputs saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
