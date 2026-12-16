
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "datasets" / "external" /
    "sifting_truth" / "DATASET.csv"
)

REPORT_DIR = (
    ROOT / "reports" /
    "sifting_truth_full_image_audit"
)

DUPLICATE_PATH = REPORT_DIR / "exact_pixel_duplicates.csv"

OUTPUT_RECORDS = REPORT_DIR / "enriched_duplicate_records.csv"
OUTPUT_GROUPS = REPORT_DIR / "duplicate_group_summary.csv"


# --------------------------------------------------
# REQUIRED COLUMNS
# --------------------------------------------------

DATASET_COLUMNS = [
    "Image_link",
    "Article_url",
    "Title",
    "News_description",
    "Results",
    "Category",
    "emotion",
    "sentiment",
]

DUPLICATE_COLUMNS = [
    "pixel_sha256",
    "duplicate_count",
    "publishers",
    "labels",
    "urls",
]


def parse_json_list(value, field_name):
    """Safely parse JSON arrays stored inside CSV cells."""
    try:
        parsed = json.loads(value)
        if not isinstance(parsed, list):
            raise ValueError("Expected a JSON list")
        return parsed
    except Exception as exc:
        raise ValueError(
            f"Could not parse {field_name}: {value}"
        ) from exc


def clean_url(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


# --------------------------------------------------
# LOAD FILES
# --------------------------------------------------

print("\n[1] Loading original dataset and duplicate report...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

if not DUPLICATE_PATH.exists():
    raise FileNotFoundError(DUPLICATE_PATH)

df = pd.read_csv(DATASET_PATH)
duplicates = pd.read_csv(DUPLICATE_PATH)

missing_dataset = set(DATASET_COLUMNS) - set(df.columns)
missing_duplicates = set(DUPLICATE_COLUMNS) - set(duplicates.columns)

if missing_dataset:
    raise ValueError(f"Missing dataset columns: {missing_dataset}")

if missing_duplicates:
    raise ValueError(f"Missing duplicate columns: {missing_duplicates}")

print(f"Dataset records: {len(df)}")
print(f"Duplicate groups: {len(duplicates)}")


# --------------------------------------------------
# NORMALIZE URLS AND BUILD LOOKUP
# --------------------------------------------------

print("\n[2] Building image URL lookup...")

df["Image_link_clean"] = df["Image_link"].map(clean_url)

url_lookup = {}

for url, group in df.groupby("Image_link_clean", sort=False):
    if url:
        url_lookup[url] = group


# --------------------------------------------------
# ENRICH EVERY DUPLICATE GROUP
# --------------------------------------------------

print("\n[3] Enriching duplicate groups with article metadata...")

record_rows = []
group_rows = []

unmatched_urls = []

for group_number, row in duplicates.iterrows():

    group_id = f"DUP_{group_number + 1:03d}"

    urls = parse_json_list(row["urls"], "urls")
    publishers = parse_json_list(row["publishers"], "publishers")
    labels = parse_json_list(row["labels"], "labels")

    if not (len(urls) == len(publishers) == len(labels)):
        raise ValueError(
            f"Array length mismatch in {group_id}"
        )

    group_records = []

    for position, url in enumerate(urls):

        url = clean_url(url)
        matches = url_lookup.get(url)

        if matches is None:
            unmatched_urls.append({
                "group_id": group_id,
                "Image_link": url,
            })
            continue

        for _, article in matches.iterrows():

            record = {
                "group_id": group_id,
                "pixel_sha256": row["pixel_sha256"],
                "group_size": int(row["duplicate_count"]),
                "position_in_group": position + 1,
                "Image_link": url,
                "reported_publisher": publishers[position],
                "reported_label": labels[position],
            }

            for column in DATASET_COLUMNS:
                record[column] = article[column]

            record_rows.append(record)
            group_records.append(record)

    group_df = pd.DataFrame(group_records)

    if group_df.empty:
        continue

    group_rows.append({
        "group_id": group_id,
        "pixel_sha256": row["pixel_sha256"],
        "duplicate_count_reported": int(row["duplicate_count"]),
        "matched_article_records": len(group_df),
        "unique_image_urls_matched": group_df["Image_link"].nunique(),
        "unique_titles": group_df["Title"].nunique(),
        "unique_article_urls": group_df["Article_url"].nunique(),
        "publishers": json.dumps(
            sorted(group_df["reported_publisher"].dropna().unique().tolist()),
            ensure_ascii=False
        ),
        "labels": json.dumps(
            sorted(group_df["Results"].dropna().unique().tolist()),
            ensure_ascii=False
        ),
        "categories": json.dumps(
            sorted(group_df["Category"].dropna().unique().tolist()),
            ensure_ascii=False
        ),
        "titles": json.dumps(
            group_df["Title"].fillna("").tolist(),
            ensure_ascii=False
        ),
        "article_urls": json.dumps(
            group_df["Article_url"].fillna("").tolist(),
            ensure_ascii=False
        ),
    })


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

print("\n[4] Saving enriched reports...")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

records_df = pd.DataFrame(record_rows)
groups_df = pd.DataFrame(group_rows)

records_df.to_csv(
    OUTPUT_RECORDS,
    index=False,
    encoding="utf-8-sig"
)

groups_df.to_csv(
    OUTPUT_GROUPS,
    index=False,
    encoding="utf-8-sig"
)

unmatched_df = pd.DataFrame(unmatched_urls)

if not unmatched_df.empty:
    unmatched_df.to_csv(
        REPORT_DIR / "unmatched_duplicate_urls.csv",
        index=False,
        encoding="utf-8-sig"
    )


# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

print("\n========== ENRICHMENT SUMMARY ==========")

print(f"Duplicate groups in source report: {len(duplicates)}")
print(f"Groups successfully enriched: {len(groups_df)}")
print(f"Enriched article records: {len(records_df)}")
print(f"Unique image URLs matched: {records_df['Image_link'].nunique() if not records_df.empty else 0}")
print(f"Unmatched URLs: {len(unmatched_df)}")

if not records_df.empty:
    print("\nLabel distribution:")
    print(records_df["Results"].value_counts(dropna=False))

    print("\nPublisher distribution:")
    print(records_df["reported_publisher"].value_counts(dropna=False))

    print("\nCross-label duplicate groups:")
    cross_label = (
        records_df.groupby("group_id")["Results"]
        .nunique(dropna=False)
    )
    print(int((cross_label > 1).sum()))

print("\nOutput files:")
print(OUTPUT_RECORDS)
print(OUTPUT_GROUPS)

if not unmatched_df.empty:
    print(REPORT_DIR / "unmatched_duplicate_urls.csv")

print("\nEnrichment completed.")
