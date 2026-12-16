
from pathlib import Path
from io import BytesIO
from urllib.parse import urlparse
from collections import defaultdict
import hashlib
import json
import time

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "datasets" / "external" /
    "sifting_truth" / "DATASET.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "sifting_truth_full_image_audit"
)

MANIFEST_PATH = OUTPUT_DIR / "full_image_manifest.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
DUPLICATES_PATH = OUTPUT_DIR / "exact_pixel_duplicates.csv"

CHECKPOINT_EVERY = 25
MAX_IMAGE_BYTES = 20 * 1024 * 1024
TIMEOUT = (10, 25)
PAUSE_SECONDS = 0.15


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


def pixel_hash(image):
    rgb = image.convert("RGB")

    payload = (
        str(rgb.size).encode("utf-8")
        + rgb.tobytes()
    )

    return hashlib.sha256(payload).hexdigest()


def save_manifest(rows):
    if not rows:
        return

    new_df = pd.DataFrame(rows)

    if MANIFEST_PATH.exists():
        old_df = pd.read_csv(
            MANIFEST_PATH,
            encoding="utf-8-sig"
        )

        combined = pd.concat(
            [old_df, new_df],
            ignore_index=True
        )

        combined = combined.drop_duplicates(
            subset=["image_url"],
            keep="last"
        )

    else:
        combined = new_df

    combined.to_csv(
        MANIFEST_PATH,
        index=False,
        encoding="utf-8-sig"
    )


def write_summary(total, manifest):
    valid = int((manifest["status"] == "VALID").sum())
    failed = int((manifest["status"] == "FAILED").sum())

    summary = {
        "total_unique_urls": total,
        "processed_urls": len(manifest),
        "valid_images": valid,
        "failed_images": failed,
        "remaining_urls": max(0, total - len(manifest)),
        "success_rate": round(valid / len(manifest), 4)
            if len(manifest) else None,
        "audit_scope": "FULL_UNIQUE_IMAGE_URL_INTEGRITY",
        "full_dataset_audit_completed": len(manifest) == total
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1] Loading dataset")

    df = pd.read_csv(
        CSV_PATH,
        encoding="utf-8-sig"
    )

    df["publisher_domain"] = (
        df["Article_url"].apply(get_publisher)
    )

    df["clean_image_url"] = (
        df["Image_link"].astype(str).str.strip()
    )

    df = df[
        df["clean_image_url"].str.startswith(
            ("http://", "https://")
        )
    ].copy()

    # One representative record per unique URL.
    unique_df = df.drop_duplicates(
        subset=["clean_image_url"],
        keep="first"
    ).copy()

    total = len(unique_df)

    print("Dataset records:", len(df))
    print("Unique image URLs:", total)

    # --------------------------------------------------------
    # Load previous checkpoint
    # --------------------------------------------------------

    print("\n[2] Checking previous checkpoint")

    if MANIFEST_PATH.exists():

        old = pd.read_csv(
            MANIFEST_PATH,
            encoding="utf-8-sig"
        )

        completed_urls = set(
            old["image_url"].dropna().astype(str)
        )

        print("Previously processed:", len(completed_urls))

    else:

        old = pd.DataFrame()
        completed_urls = set()

        print("No previous checkpoint found.")

    pending = unique_df[
        ~unique_df["clean_image_url"].isin(completed_urls)
    ].reset_index(drop=True)

    print("Remaining URLs:", len(pending))

    if len(pending) == 0:
        print("\nAll URLs already processed.")
        return

    # --------------------------------------------------------
    # Download and validate
    # --------------------------------------------------------

    print("\n[3] Starting full integrity audit")

    session = requests.Session()

    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; ResearchAudit/1.0)"
    })

    batch = []

    try:

        for index, row in pending.iterrows():

            url = row["clean_image_url"]

            result = {
                "image_url": url,
                "publisher": row["publisher_domain"],
                "label": row["Results"],
                "status": "FAILED",
                "http_status": None,
                "content_type": None,
                "file_size_bytes": None,
                "width": None,
                "height": None,
                "format": None,
                "raw_sha256": None,
                "pixel_sha256": None,
                "error": None
            }

            response = None

            try:

                response = session.get(
                    url,
                    timeout=TIMEOUT,
                    stream=True
                )

                result["http_status"] = response.status_code

                response.raise_for_status()

                result["content_type"] = (
                    response.headers.get("Content-Type", "")
                )

                content = bytearray()

                for chunk in response.iter_content(65536):

                    if not chunk:
                        continue

                    content.extend(chunk)

                    if len(content) > MAX_IMAGE_BYTES:
                        raise ValueError(
                            "Image exceeds 20 MB limit"
                        )

                result["file_size_bytes"] = len(content)

                result["raw_sha256"] = hashlib.sha256(
                    content
                ).hexdigest()

                with Image.open(BytesIO(content)) as image:

                    image.load()

                    result["width"] = image.width
                    result["height"] = image.height
                    result["format"] = image.format

                    result["pixel_sha256"] = pixel_hash(image)

                result["status"] = "VALID"

            except (
                requests.RequestException,
                UnidentifiedImageError,
                OSError,
                ValueError
            ) as error:

                result["error"] = (
                    f"{type(error).__name__}: {error}"
                )

            except Exception as error:

                result["error"] = (
                    f"Unexpected {type(error).__name__}: {error}"
                )

            finally:

                if response is not None:
                    response.close()

            batch.append(result)

            processed_now = index + 1

            print(
                f"[{processed_now}/{len(pending)}] "
                f"{result['status']} | "
                f"{result['publisher']} | "
                f"{result['error'] or ''}"
            )

            if len(batch) >= CHECKPOINT_EVERY:

                save_manifest(batch)
                batch.clear()

                current = pd.read_csv(
                    MANIFEST_PATH,
                    encoding="utf-8-sig"
                )

                summary = write_summary(total, current)

                print(
                    "[CHECKPOINT]",
                    summary["processed_urls"],
                    "/",
                    total
                )

            time.sleep(PAUSE_SECONDS)

    except KeyboardInterrupt:

        print("\n[INTERRUPTED] Saving current checkpoint...")

    finally:

        save_manifest(batch)
        session.close()

    # --------------------------------------------------------
    # Final manifest and duplicate analysis
    # --------------------------------------------------------

    if not MANIFEST_PATH.exists():
        print("No manifest was generated.")
        return

    manifest = pd.read_csv(
        MANIFEST_PATH,
        encoding="utf-8-sig"
    )

    summary = write_summary(total, manifest)

    print("\n[4] Analyzing exact pixel duplicates")

    valid = manifest[
        (manifest["status"] == "VALID")
        & manifest["pixel_sha256"].notna()
    ]

    duplicate_rows = []

    for digest, group in valid.groupby("pixel_sha256"):

        if len(group) > 1:

            duplicate_rows.append({
                "pixel_sha256": digest,
                "duplicate_count": len(group),
                "publishers": json.dumps(
                    group["publisher"].tolist(),
                    ensure_ascii=False
                ),
                "labels": json.dumps(
                    group["label"].tolist(),
                    ensure_ascii=False
                ),
                "urls": json.dumps(
                    group["image_url"].tolist(),
                    ensure_ascii=False
                )
            })

    pd.DataFrame(duplicate_rows).to_csv(
        DUPLICATES_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== FINAL SUMMARY ==========")

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4
        )
    )

    print("\nExact pixel duplicate groups:", len(duplicate_rows))

    print("\nOutputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
