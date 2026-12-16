from pathlib import Path
from collections import defaultdict
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT / "datasets" / "processed" / "vldbench"
    / "embeddings" / "manifest.csv"
)

OUTPUT_DIR = ROOT / "results" / "vldbench" / "image_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "vector-institute/VLDBench"


# ============================================================
# LOAD MANIFEST
# ============================================================

print("Loading manifest...")

manifest = pd.read_csv(MANIFEST_PATH)

manifest = manifest.set_index("unique_id", drop=False)

print(f"Manifest records: {len(manifest)}")


# ============================================================
# LOAD ORIGINAL IMAGES
# ============================================================

print("\nLoading VLDBench images...")

dataset = load_dataset(
    DATASET_NAME,
    split="train"
)

dataset = dataset.select_columns([
    "unique_id",
    "image"
])

print(f"Original dataset records: {len(dataset)}")
print(f"Filtered manifest records: {len(manifest)}")

manifest_ids = set(manifest.index)

print(
    f"Excluded from experimental manifest: "
    f"{len(dataset) - len(manifest)} (approximately)"
)


# ============================================================
# IMAGE HASHING
# ============================================================

def image_hash(image_data):

    if isinstance(image_data, dict):

        if image_data.get("bytes") is not None:
            from io import BytesIO
            image = Image.open(
                BytesIO(image_data["bytes"])
            )

        elif image_data.get("path") is not None:
            image = Image.open(image_data["path"])

        else:
            raise ValueError("Unsupported image dictionary")

    else:
        image = image_data

    image = image.convert("RGB")

    # Canonical pixel representation.
    # Ignores file format and metadata differences.
    image_array = np.asarray(image, dtype=np.uint8)

    digest = hashlib.sha256(
        image_array.tobytes()
    ).hexdigest()

    return digest, image.width, image.height


# ============================================================
# PROCESS ALL IMAGES
# ============================================================
image_records = []
failed_images = []
processed_ids = set()
excluded_records = 0

for index in tqdm(range(len(dataset)), desc="Hashing images"):

    record = dataset[index]
    unique_id = record["unique_id"]

    # Skip records excluded during dataset preprocessing.
    if unique_id not in manifest_ids:
        excluded_records += 1
        continue

    metadata = manifest.loc[unique_id]

    try:

        digest, width, height = image_hash(
            record["image"]
        )

        image_records.append({
            "unique_id": unique_id,
            "image_hash": digest,
            "width": width,
            "height": height,
            "publisher": metadata["publisher_group"],
            "split": metadata["split"],
            "label": int(metadata["label"])
        })

        processed_ids.add(unique_id)

    except Exception as error:

        failed_images.append({
            "unique_id": unique_id,
            "error": str(error)
        })


# Verify that every manifest record was found.
missing_ids = manifest_ids - processed_ids

print(f"\nExcluded original records: {excluded_records}")
print(f"Processed experimental records: {len(processed_ids)}")
print(f"Missing manifest records: {len(missing_ids)}")

if missing_ids:
    print("Example missing IDs:", list(missing_ids)[:10])

assert not missing_ids, (
    "Some experimental records were not found in the original dataset."
)

# Convert processed records into DataFrame
images_df = pd.DataFrame(image_records)

print("\nImage inventory created.")
print(f"Records: {len(images_df)}")
print(f"Unique image hashes: {images_df['image_hash'].nunique()}")

# ============================================================
# IDENTIFY DUPLICATE GROUPS
# ============================================================

duplicate_mask = images_df.duplicated(
    "image_hash",
    keep=False
)

duplicates = images_df[duplicate_mask].copy()

duplicate_groups = []

for digest, group in duplicates.groupby("image_hash"):

    duplicate_groups.append({
        "image_hash": digest,
        "records": len(group),
        "unique_publishers": group["publisher"].nunique(),
        "unique_labels": group["label"].nunique(),
        "splits": sorted(group["split"].unique().tolist()),
        "unique_ids": group["unique_id"].tolist(),
        "publishers": group["publisher"].tolist(),
        "labels": group["label"].tolist()
    })


# ============================================================
# CROSS-SPLIT DUPLICATES
# ============================================================

cross_split_groups = [
    group for group in duplicate_groups
    if len(group["splits"]) > 1
]

cross_publisher_groups = [
    group for group in duplicate_groups
    if group["unique_publishers"] > 1
]

conflicting_label_groups = [
    group for group in duplicate_groups
    if group["unique_labels"] > 1
]


# ============================================================
# SUMMARY
# ============================================================

unique_image_count = images_df["image_hash"].nunique()

summary = {
    "dataset": DATASET_NAME,
    "total_manifest_records": int(len(manifest)),
    "successfully_hashed_images": int(len(images_df)),
    "failed_images": int(len(failed_images)),

    "unique_image_hashes": int(unique_image_count),

    "duplicate_records": int(len(duplicates)),
    "duplicate_image_groups": int(len(duplicate_groups)),

    "cross_publisher_duplicate_groups": int(
        len(cross_publisher_groups)
    ),

    "cross_split_duplicate_groups": int(
        len(cross_split_groups)
    ),

    "conflicting_label_duplicate_groups": int(
        len(conflicting_label_groups)
    )
}


# ============================================================
# SAVE OUTPUTS
# ============================================================

images_df.to_csv(
    OUTPUT_DIR / "image_hash_inventory.csv",
    index=False
)

duplicates.to_csv(
    OUTPUT_DIR / "duplicate_image_records.csv",
    index=False
)

pd.DataFrame(duplicate_groups).to_json(
    OUTPUT_DIR / "duplicate_image_groups.json",
    orient="records",
    indent=4
)

with open(
    OUTPUT_DIR / "image_duplicate_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

if failed_images:

    pd.DataFrame(failed_images).to_csv(
        OUTPUT_DIR / "failed_images.csv",
        index=False
    )


# ============================================================
# DISPLAY REPORT
# ============================================================

print("\n" + "=" * 65)
print("VLDBENCH IMAGE DUPLICATE AUDIT")
print("=" * 65)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nCross-split duplicate examples:")

for group in cross_split_groups[:10]:

    print({
        "image_hash": group["image_hash"][:16],
        "records": group["records"],
        "publishers": group["publishers"],
        "splits": group["splits"],
        "labels": group["labels"]
    })

print("\nConflicting-label duplicate examples:")

for group in conflicting_label_groups[:10]:

    print({
        "image_hash": group["image_hash"][:16],
        "records": group["records"],
        "publishers": group["publishers"],
        "labels": group["labels"]
    })

print("\nAudit saved to:")
print(OUTPUT_DIR)