from pathlib import Path
import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = (
    ROOT / "results" / "vldbench"
    / "image_audit"
)

CONFLICT_DIR = AUDIT_DIR / "conflict_analysis"
OUTPUT_DIR = CONFLICT_DIR / "context"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD CONFLICT GROUPS
# --------------------------------------------------

duplicates = pd.read_csv(
    AUDIT_DIR / "duplicate_image_records.csv"
)

stats = pd.read_csv(
    CONFLICT_DIR / "all_duplicate_group_statistics.csv"
)

conflict_hashes = stats.loc[
    stats["unique_labels"] > 1
].sort_values(
    "records",
    ascending=False
)

# Inspect the 20 largest conflicting image groups.
selected_hashes = set(
    conflict_hashes.head(20)["image_hash"]
)

selected_records = duplicates[
    duplicates["image_hash"].isin(selected_hashes)
].copy()

target_ids = set(selected_records["unique_id"])

print("Selected image groups:", len(selected_hashes))
print("Articles to inspect:", len(target_ids))

# --------------------------------------------------
# LOAD ONLY REQUIRED DATASET COLUMNS
# --------------------------------------------------

print("\nLoading article context...")

dataset = load_dataset(
    "vector-institute/VLDBench",
    split="train"
)

wanted_columns = [
    "unique_id",
    "headline",
    "article_text",
    "image_description",
    "date_published",
    "canonical_link",
    "outlet",
    "text_label",
    "multimodal_label",
    "news_category"
]

available_columns = [
    col for col in wanted_columns
    if col in dataset.column_names
]

dataset = dataset.select_columns(available_columns)

# --------------------------------------------------
# EXTRACT MATCHING ARTICLES
# --------------------------------------------------

articles = []

for record in dataset:

    uid = record["unique_id"]

    if uid not in target_ids:
        continue

    articles.append({
        "unique_id": uid,
        "headline": record.get("headline"),
        "image_description": record.get("image_description"),
        "date_published": record.get("date_published"),
        "canonical_link": record.get("canonical_link"),
        "outlet": record.get("outlet"),
        "text_label": record.get("text_label"),
        "multimodal_label": record.get("multimodal_label"),
        "news_category": record.get("news_category"),
        "article_text": str(
            record.get("article_text") or ""
        )[:500]
    })

articles_df = pd.DataFrame(articles)

# --------------------------------------------------
# ATTACH IMAGE HASH AND EXPERIMENT LABEL
# --------------------------------------------------

articles_df = articles_df.merge(
    selected_records[
        [
            "unique_id",
            "image_hash",
            "publisher",
            "split",
            "label"
        ]
    ],
    on="unique_id",
    how="left",
    validate="one_to_one"
)

# --------------------------------------------------
# LABEL DISAGREEMENT ANALYSIS
# --------------------------------------------------

if {
    "text_label",
    "multimodal_label"
}.issubset(articles_df.columns):

    articles_df["source_labels_disagree"] = (
        articles_df["text_label"]
        != articles_df["multimodal_label"]
    )

# --------------------------------------------------
# DISPLAY TOP CONFLICT GROUPS
# --------------------------------------------------

for digest in (
    conflict_hashes.head(10)["image_hash"]
):

    group = articles_df[
        articles_df["image_hash"] == digest
    ]

    print("\n" + "=" * 85)
    print(f"IMAGE HASH: {digest[:20]}")
    print(f"ARTICLE COUNT: {len(group)}")
    print("=" * 85)

    for _, row in group.iterrows():

        print("\nHeadline:", row.get("headline"))
        print("Publisher:", row.get("publisher"))
        print("Experiment label:", row.get("label"))
        print("Text label:", row.get("text_label"))
        print("Multimodal label:", row.get("multimodal_label"))
        print("Image description:", row.get("image_description"))
        print("Date:", row.get("date_published"))
        print("Article:", row.get("canonical_link"))

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

articles_df.to_csv(
    OUTPUT_DIR / "top_conflict_article_context.csv",
    index=False
)

print("\nTotal article contexts:", len(articles_df))
print("Saved:", OUTPUT_DIR)
