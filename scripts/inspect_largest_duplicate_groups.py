
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "reports"
    / "sifting_truth_full_image_audit"
    / "duplicate_group_summary.csv"
)

df = pd.read_csv(INPUT)

# Select the four largest groups
largest = df.sort_values(
    "duplicate_count_reported",
    ascending=False
).head(4)

for _, row in largest.iterrows():

    print("\n" + "=" * 90)
    print(f"GROUP: {row['group_id']}")
    print(f"IMAGE COPIES: {row['duplicate_count_reported']}")
    print(f"ARTICLE RECORDS: {row['matched_article_records']}")
    print(f"UNIQUE TITLES: {row['unique_titles']}")

    print("\nCATEGORIES:")
    print(row["categories"])

    print("\nARTICLE TITLES:")

    titles = json.loads(row["titles"])

    for index, title in enumerate(titles, start=1):
        print(f"{index}. {title}")

    print("\nARTICLE URLS:")

    urls = json.loads(row["article_urls"])

    for url in urls:
        print(url)

print("\nInspection completed.")
