from datasets import load_dataset, Image
from PIL import Image as PILImage
from io import BytesIO
from collections import Counter
import hashlib
import pandas as pd

DATASET = "vector-institute/VLDBench"

print("Loading VLDBench...")
ds = load_dataset(DATASET, split="train")
ds = ds.cast_column("image", Image(decode=False))

df = ds.to_pandas()

print("\n--- DATASET OVERVIEW ---")
print("Records:", len(df))
print("Columns:", list(df.columns))

# 1. Missing essential fields
print("\n--- MISSING VALUES ---")
for col in ["unique_id", "article_text", "outlet",
            "text_label", "multimodal_label"]:
    if col in df:
        print(f"{col}: {df[col].isna().sum()}")

# 2. Image payload availability across all records
print("\n--- IMAGE PAYLOAD CHECK ---")
missing_images = 0

for item in ds["image"]:
    if not item or not item.get("bytes"):
        missing_images += 1

print("Missing image payloads:", missing_images)

# 3. Decode a small sample of images
print("\n--- IMAGE DECODING (100-SAMPLE PILOT) ---")
valid, invalid = 0, 0

for i in range(min(100, len(ds))):
    item = ds[i]["image"]

    try:
        if item.get("bytes"):
            img = PILImage.open(BytesIO(item["bytes"]))
        elif item.get("path"):
            img = PILImage.open(item["path"])
        else:
            raise ValueError("Empty image")

        img.verify()
        valid += 1

    except Exception:
        invalid += 1

print("Successfully decoded:", valid)
print("Failed:", invalid)

# 4. Duplicate checks
print("\n--- DUPLICATE CHECKS ---")

for col in ["unique_id", "source_url", "canonical_link"]:
    if col in df:
        print(f"Duplicate {col}:",
              df[col].dropna().duplicated().sum())

def text_hash(value):
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()

text_hashes = df["article_text"].apply(text_hash)
print("Duplicate normalized articles:",
      text_hashes.dropna().duplicated().sum())

# 5. Label distributions
print("\n--- LABEL DISTRIBUTION ---")
for col in ["text_label", "multimodal_label"]:
    if col in df:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False))

# 6. Publisher distribution
print("\n--- TOP PUBLISHERS ---")
print(df["outlet"].value_counts().head(15))

from urllib.parse import urlparse

print("\n--- SOURCE URL INVESTIGATION ---")

print("\nSample source_url values:")
for url in df["source_url"].dropna().drop_duplicates().head(10):
    print(url)

print("\nSample canonical_link values:")
for url in df["canonical_link"].dropna().head(5):
    print(url)

print("\nDistinct source URLs:", df["source_url"].nunique())
print("Distinct outlets:", df["outlet"].nunique())

print("\nOutlets associated with each source URL:")
print(
    df.groupby("source_url")["outlet"]
      .nunique()
      .sort_values(ascending=False)
      .head(15)
)

print("\nRecords per source URL:")
print(df["source_url"].value_counts().head(15))

print("\n--- AUDIT COMPLETE ---")

import tldextract

def get_publisher_domain(url):
    if not isinstance(url, str):
        return None

    extracted = tldextract.extract(url)
    return f"{extracted.domain}.{extracted.suffix}".lower()

df["publisher_group"] = df["source_url"].apply(get_publisher_domain)

print("\n--- NORMALIZED PUBLISHER GROUPS ---")
print("Unique publisher groups:", df["publisher_group"].nunique())

print("\nRecords per publisher:")
print(df["publisher_group"].value_counts())

print("\nLabel distribution per publisher:")
print(pd.crosstab(df["publisher_group"], df["multimodal_label"]))