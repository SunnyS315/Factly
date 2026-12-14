
from pathlib import Path
import re
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw" / "isot"
PROCESSED = ROOT / "datasets" / "processed" / "isot"
OUT = ROOT / "reports" / "isot"
OUT.mkdir(parents=True, exist_ok=True)

def normalize(value):
    value = str(value).lower().strip()
    return re.sub(r"\s+", " ", value)

def article_key(title, text):
    return normalize(title) + " " + normalize(text)

print("Loading original ISOT files...")

fake = pd.read_csv(RAW / "Fake.csv")
real = pd.read_csv(RAW / "True.csv")

fake["label"] = 0
real["label"] = 1

raw = pd.concat([fake, real], ignore_index=True)
raw["article_key"] = [
    article_key(t, x)
    for t, x in zip(raw["title"], raw["text"])
]
raw["title_key"] = raw["title"].map(normalize)

# Metadata lookup for processed articles
metadata = raw.drop_duplicates("article_key").set_index("article_key")

splits = {}
for name in ["train", "validation", "test"]:
    df = pd.read_csv(PROCESSED / f"{name}.csv").fillna("")
    df["article_key"] = df["input_text"].map(normalize)
    splits[name] = df

# Match processed data with original metadata
matched_rows = []

for split_name, df in splits.items():
    for _, row in df.iterrows():
        key = row["article_key"]

        if key in metadata.index:
            original = metadata.loc[key]
            matched_rows.append({
                "split": split_name,
                "label": int(row["label"]),
                "subject": original["subject"],
                "date": original["date"],
                "title": original["title"],
                "title_key": normalize(original["title"])
            })

matched = pd.DataFrame(matched_rows)

print("\n========== METADATA MATCH ==========")
print("Processed articles:", sum(len(x) for x in splits.values()))
print("Matched to original metadata:", len(matched))
print("Unmatched:", sum(len(x) for x in splits.values()) - len(matched))

if not matched.empty:
    matched.to_csv(OUT / "matched_metadata.csv", index=False)

    # Subject distribution
    subject_table = pd.crosstab(
        matched["subject"],
        matched["label"],
        margins=True
    )
    subject_table.to_csv(OUT / "subject_label_distribution.csv")

    # Publication year distribution
    matched["parsed_date"] = pd.to_datetime(
        matched["date"], errors="coerce"
    )
    matched["year"] = matched["parsed_date"].dt.year

    year_table = pd.crosstab(
        matched["year"],
        matched["label"],
        margins=True
    )
    year_table.to_csv(OUT / "year_label_distribution.csv")

    # Label distribution per split
    split_table = pd.crosstab(
        matched["split"],
        matched["label"]
    )
    split_table.to_csv(OUT / "split_label_distribution.csv")

    print("\nSubject distribution:")
    print(subject_table)

    print("\nYear distribution:")
    print(year_table)

    print("\nSplit distribution:")
    print(split_table)

# Exact article overlap between splits
print("\n========== CROSS-SPLIT OVERLAP ==========")

overlap_report = {}

names = list(splits.keys())

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]

        keys_a = set(splits[a]["article_key"])
        keys_b = set(splits[b]["article_key"])

        titles_a = set(
            matched.loc[matched["split"] == a, "title_key"]
        ) if not matched.empty else set()

        titles_b = set(
            matched.loc[matched["split"] == b, "title_key"]
        ) if not matched.empty else set()

        article_overlap = len(keys_a.intersection(keys_b))
        title_overlap = len(titles_a.intersection(titles_b))

        overlap_report[f"{a}_vs_{b}"] = {
            "exact_article_overlap": article_overlap,
            "exact_title_overlap": title_overlap
        }

        print(f"{a} vs {b}:")
        print("  Exact article overlap:", article_overlap)
        print("  Exact title overlap:", title_overlap)

with open(OUT / "audit_summary.json", "w") as f:
    json.dump({
        "processed_records": sum(len(x) for x in splits.values()),
        "matched_metadata_records": len(matched),
        "overlap": overlap_report,
        "subject_metadata_available": "subject" in raw.columns,
        "date_metadata_available": "date" in raw.columns,
        "publisher_column_available": any(
            c.lower() in ["publisher", "source", "domain"]
            for c in raw.columns
        )
    }, f, indent=4)

print("\nISOT audit completed.")
print("Reports saved to:", OUT)
