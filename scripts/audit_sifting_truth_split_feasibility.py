
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "datasets/external/sifting_truth/DATASET.csv"
IMAGE_AUDIT_PATH = ROOT / "reports/sifting_truth_full_image_audit/full_image_manifest.csv"
OUTPUT_DIR = ROOT / "reports/sifting_truth_split_feasibility"

SEED = 42
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Extract publisher domain
df["publisher"] = (
    df["Article_url"].astype(str)
    .str.extract(r"https?://(?:www\.)?([^/]+)", expand=False)
    .str.lower()
)

# Normalize binary labels
df["label"] = df["Results"].astype(str).str.strip()
valid_labels = {"सच", "झूठ"}
df = df[df["label"].isin(valid_labels)].copy()

# Load full image manifest and identify exact duplicate groups
manifest = pd.read_csv(IMAGE_AUDIT_PATH)

print("Manifest columns:", manifest.columns.tolist())

# Find likely URL and hash columns without assuming their names
url_col = next(
    (c for c in manifest.columns if c.lower() in
     ["image_url", "url", "image_link"]),
    None
)
hash_col = "pixel_sha256"

if url_col is None or hash_col is None:
    raise ValueError(
        "Could not identify image URL/hash columns. "
        f"Available columns: {manifest.columns.tolist()}"
    )

manifest = manifest[[url_col, hash_col]].dropna().copy()
manifest[url_col] = manifest[url_col].astype(str)
manifest[hash_col] = manifest[hash_col].astype(str)

# Exact same pixel hash = same group, including repeated URLs
hash_by_url = (
    manifest.drop_duplicates(url_col)
    .set_index(url_col)[hash_col]
    .to_dict()
)

df["image_hash"] = df["Image_link"].astype(str).map(hash_by_url)

if df["image_hash"].isna().any():
    missing = int(df["image_hash"].isna().sum())
    raise ValueError(
        f"{missing} dataset rows have no matched image hash. "
        "Do not proceed with incomplete grouping."
    )

# Group all records with identical image hashes
df["group_id"] = df["image_hash"]

print("\nDATASET OVERVIEW")
print("Records:", len(df))
print("Publishers:", df["publisher"].nunique())
print("Image groups:", df["group_id"].nunique())
print("Duplicate groups:", int(
    (df.groupby("group_id").size() > 1).sum()
))

print("\nPUBLISHER x LABEL")
print(pd.crosstab(df["publisher"], df["label"]))

# OneIndia-only grouped stratified split.
# GroupShuffleSplit prevents duplicate-image groups crossing splits.
oneindia = df[df["publisher"] == "hindi.oneindia.com"].copy()

if oneindia["label"].nunique() != 2:
    raise ValueError("OneIndia does not contain both labels.")

# Approximate 70/15/15 split using two group-level holdouts.
first_split = GroupShuffleSplit(
    n_splits=1, test_size=0.30, random_state=SEED
)

train_idx, temp_idx = next(
    first_split.split(
        oneindia,
        oneindia["label"],
        groups=oneindia["group_id"]
    )
)

train = oneindia.iloc[train_idx].copy()
temp = oneindia.iloc[temp_idx].copy()

second_split = GroupShuffleSplit(
    n_splits=1, test_size=0.50, random_state=SEED
)

val_idx, test_idx = next(
    second_split.split(
        temp,
        temp["label"],
        groups=temp["group_id"]
    )
)

val = temp.iloc[val_idx].copy()
test = temp.iloc[test_idx].copy()

splits = {
    "train": train,
    "validation": val,
    "test": test
}

print("\nONEINDIA GROUPED SPLIT")
for name, part in splits.items():
    print(f"\n{name.upper()}:")
    print("Records:", len(part))
    print("Groups:", part["group_id"].nunique())
    print("Labels:")
    print(part["label"].value_counts().to_dict())

# Check group leakage
group_sets = {
    name: set(part["group_id"])
    for name, part in splits.items()
}

leakage = {
    "train_validation": len(group_sets["train"] & group_sets["validation"]),
    "train_test": len(group_sets["train"] & group_sets["test"]),
    "validation_test": len(group_sets["validation"] & group_sets["test"])
}

print("\nGROUP LEAKAGE:", leakage)

# Save split membership only; never modify source dataset
membership = pd.concat([
    part.assign(split=name)
    for name, part in splits.items()
])

membership[[
    "Article_url", "Image_link", "image_hash",
    "publisher", "label", "split"
]].to_csv(
    OUTPUT_DIR / "oneindia_grouped_split_membership.csv",
    index=False
)

# Publisher-held-out feasibility
publisher_report = (
    df.groupby(["publisher", "label"])
    .size()
    .unstack(fill_value=0)
)

publisher_report["total"] = publisher_report.sum(axis=1)
publisher_report["has_both_labels"] = (
    (publisher_report.get("सच", 0) > 0) &
    (publisher_report.get("झूठ", 0) > 0)
)

publisher_report.to_csv(
    OUTPUT_DIR / "publisher_label_feasibility.csv"
)

summary = {
    "seed": SEED,
    "total_records": int(len(df)),
    "total_image_groups": int(df["group_id"].nunique()),
    "oneindia_records": int(len(oneindia)),
    "oneindia_label_counts": {
        str(k): int(v)
        for k, v in oneindia["label"].value_counts().items()
    },
    "splits": {
        name: {
            "records": int(len(part)),
            "groups": int(part["group_id"].nunique()),
            "labels": {
                str(k): int(v)
                for k, v in part["label"].value_counts().items()
            }
        }
        for name, part in splits.items()
    },
    "group_leakage": leakage,
    "publishers_with_both_labels": int(
        publisher_report["has_both_labels"].sum()
    ),
    "note": (
        "GroupShuffleSplit preserves image groups but does not guarantee "
        "label stratification. Inspect split label counts before acceptance."
    )
}

with open(OUTPUT_DIR / "split_feasibility_summary.json", "w",
          encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\nPUBLISHER HELD-OUT FEASIBILITY")
print(publisher_report)

print("\nSaved reports to:", OUTPUT_DIR)
print("AUDIT COMPLETE")
