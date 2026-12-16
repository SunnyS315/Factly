
import ast
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "external" / "sifting_truth" / "DATASET.csv"
DUPLICATES = ROOT / "reports" / "sifting_truth_full_image_audit" / "exact_pixel_duplicates.csv"
OUT = ROOT / "reports" / "sifting_truth_full_image_audit"

def parse_list(value):
    if pd.isna(value):
        return []
    try:
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception:
            return []

def publisher(url):
    try:
        host = urlparse(str(url)).netloc.lower()
        return host.removeprefix("www.")
    except Exception:
        return ""

df = pd.read_csv(DATASET).fillna("")
dup = pd.read_csv(DUPLICATES)

# Match every duplicate image URL to its original article records.
url_to_records = {}
for _, row in df.iterrows():
    url = str(row["Image_link"]).strip()
    if url:
        url_to_records.setdefault(url, []).append(row)

results = []

for idx, group in dup.iterrows():
    urls = parse_list(group["urls"])
    records = []

    for url in urls:
        records.extend(url_to_records.get(str(url).strip(), []))

    titles = list(dict.fromkeys(
        str(r["Title"]).strip() for r in records if str(r["Title"]).strip()
    ))
    categories = sorted(set(
        str(r["Category"]).strip() for r in records if str(r["Category"]).strip()
    ))
    labels = sorted(set(
        str(r["Results"]).strip() for r in records if str(r["Results"]).strip()
    ))
    publishers = sorted(set(
        publisher(r["Article_url"]) for r in records if r["Article_url"]
    ))

    # Triage priority only; this is NOT an automatic visual classification.
    count = len(records)
    if len(categories) >= 3 or (count >= 5 and len(titles) >= 5):
        priority = "HIGH"
    elif count >= 3:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    results.append({
        "group_id": f"DUP_{idx + 1:03d}",
        "duplicate_count_from_report": int(group["duplicate_count"]),
        "matched_article_records": count,
        "unique_image_urls": len(set(urls)),
        "unique_titles": len(titles),
        "category_count": len(categories),
        "categories": " | ".join(categories),
        "labels": " | ".join(labels),
        "publishers": " | ".join(publishers),
        "cross_label": len(labels) > 1,
        "cross_publisher": len(publishers) > 1,
        "review_priority": priority,
        "sample_titles": " || ".join(titles[:5]),
        "image_urls": " || ".join(urls[:5]),
    })

audit = pd.DataFrame(results).sort_values(
    ["review_priority", "matched_article_records"],
    ascending=[True, False]
)

OUT.mkdir(parents=True, exist_ok=True)
output = OUT / "duplicate_group_metadata_audit.csv"
audit.to_csv(output, index=False, encoding="utf-8-sig")

print("\n========== DUPLICATE GROUP AUDIT ==========")
print("Groups examined:", len(audit))
print("Matched article records:", audit["matched_article_records"].sum())
print("\nReview priority:")
print(audit["review_priority"].value_counts().to_string())
print("\nCross-label groups:", audit["cross_label"].sum())
print("Cross-publisher groups:", audit["cross_publisher"].sum())
print("\nTop 15 groups for review:")
print(audit[[
    "group_id", "matched_article_records", "unique_titles",
    "category_count", "review_priority"
]].head(15).to_string(index=False))
print("\nSaved:", output)
print("Original dataset was not modified.")
