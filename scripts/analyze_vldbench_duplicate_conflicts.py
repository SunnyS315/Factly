from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = ROOT / "results" / "vldbench" / "image_audit"
DATA_DIR = ROOT / "datasets" / "processed" / "vldbench" / "embeddings"

duplicate_path = AUDIT_DIR / "duplicate_image_records.csv"
manifest_path = DATA_DIR / "manifest.csv"

OUTPUT_DIR = AUDIT_DIR / "conflict_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

duplicates = pd.read_csv(duplicate_path)
manifest = pd.read_csv(manifest_path)

print("Duplicate records:", len(duplicates))

# Add article information.
duplicates = duplicates.merge(
    manifest[
        ["unique_id", "outlet", "canonical_link", "label_name"]
    ],
    on="unique_id",
    how="left",
    validate="one_to_one"
)

# --------------------------------------------------
# FIND CONFLICTING IMAGE GROUPS
# --------------------------------------------------

group_stats = duplicates.groupby("image_hash").agg(
    records=("unique_id", "count"),
    unique_labels=("label", "nunique"),
    unique_publishers=("publisher", "nunique"),
    unique_articles=("canonical_link", "nunique"),
    train_records=("split", lambda x: (x == "train").sum()),
    test_records=("split", lambda x: (x == "test").sum())
).reset_index()

conflict_hashes = group_stats.loc[
    group_stats["unique_labels"] > 1,
    "image_hash"
]

conflicts = duplicates[
    duplicates["image_hash"].isin(conflict_hashes)
].copy()

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("CONFLICTING IMAGE ANALYSIS")
print("=" * 65)

print("Conflicting image groups:", len(conflict_hashes))
print("Records in conflicting groups:", len(conflicts))

print(
    "Distinct articles in conflicting groups:",
    conflicts["canonical_link"].nunique()
)

print(
    "Publishers involved:",
    conflicts["publisher"].nunique()
)

print(
    "Groups with different articles:",
    int(
        group_stats.loc[
            group_stats["image_hash"].isin(conflict_hashes),
            "unique_articles"
        ].gt(1).sum()
    )
)

print(
    "Groups with conflicting labels and multiple publishers:",
    int(
        (
            group_stats["image_hash"].isin(conflict_hashes)
            & (group_stats["unique_publishers"] > 1)
        ).sum()
    )
)

# --------------------------------------------------
# LABEL DISTRIBUTION
# --------------------------------------------------

print("\nLabel distribution in conflicting records:")

print(
    conflicts["label_name"].value_counts(dropna=False)
)

# --------------------------------------------------
# PUBLISHER-WISE CONFLICTS
# --------------------------------------------------

print("\nConflicting records by publisher:")

publisher_summary = conflicts.groupby("publisher").agg(
    records=("unique_id", "count"),
    conflicting_groups=("image_hash", "nunique"),
    unique_articles=("canonical_link", "nunique")
).sort_values(
    "conflicting_groups",
    ascending=False
)

print(publisher_summary.to_string())

# --------------------------------------------------
# MOST REUSED CONFLICTING IMAGES
# --------------------------------------------------

print("\nTop 15 conflicting image groups:")

top_groups = group_stats[
    group_stats["image_hash"].isin(conflict_hashes)
].sort_values(
    "records",
    ascending=False
).head(15)

print(top_groups.to_string(index=False))

# --------------------------------------------------
# SAVE DETAILED RECORDS
# --------------------------------------------------

conflicts.to_csv(
    OUTPUT_DIR / "conflicting_image_records.csv",
    index=False
)

group_stats.to_csv(
    OUTPUT_DIR / "all_duplicate_group_statistics.csv",
    index=False
)

publisher_summary.to_csv(
    OUTPUT_DIR / "publisher_conflict_summary.csv"
)

top_groups.to_csv(
    OUTPUT_DIR / "top_conflicting_image_groups.csv",
    index=False
)

print("\nSaved analysis to:")
print(OUTPUT_DIR)
