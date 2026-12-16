
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "datasets" / "external" /
    "sifting_truth" / "DATASET.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "external" /
    "sifting_truth_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

print("Records:", len(df))
print("Columns:", list(df.columns))

required = [
    "Article_url",
    "Title",
    "News_description",
    "Image_link",
    "Results",
    "Category",
    "main_news",
    "emotion",
    "sentiment",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")


# --------------------------------------------------
# LABEL AUDIT
# --------------------------------------------------

print("\nRESULTS COLUMN AUDIT")

print("Unique values:")
print(df["Results"].value_counts(dropna=False).to_string())

print("\nCategory distribution:")
print(df["Category"].value_counts(dropna=False).to_string())

# Do not assume Results is the binary misinformation label.
# Preserve original values for manual verification.


# --------------------------------------------------
# MISSING VALUES
# --------------------------------------------------

print("\nMISSING VALUE AUDIT")

for col in required:
    print(
        f"{col}: {df[col].isna().sum()} "
        f"({df[col].isna().mean() * 100:.2f}%)"
    )


# --------------------------------------------------
# SOURCE AUDIT
# --------------------------------------------------

def extract_domain(value):

    if pd.isna(value):
        return "missing"

    try:
        domain = urlparse(str(value)).netloc.lower()
        return domain.removeprefix("www.") or "invalid"
    except Exception:
        return "invalid"


df["source_domain"] = df["Article_url"].apply(
    extract_domain
)

print("\nSOURCE DISTRIBUTION")

print(
    df["source_domain"]
    .value_counts()
    .to_string()
)

source_results = pd.crosstab(
    df["source_domain"],
    df["Results"]
)

print("\nSOURCE VS RESULTS")

print(source_results.to_string())

source_results.to_csv(
    OUTPUT_DIR / "source_results_distribution.csv"
)


# --------------------------------------------------
# TEXT LENGTH
# --------------------------------------------------

print("\nTEXT LENGTH AUDIT")

for col in ["Title", "News_description", "main_news"]:

    lengths = (
        df[col]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    print(f"\n{col}")
    print(lengths.describe().round(2))


# --------------------------------------------------
# IMAGE URL AUDIT
# --------------------------------------------------

df["image_url"] = (
    df["Image_link"]
    .fillna("")
    .astype(str)
    .str.strip()
)

valid_urls = df[
    df["image_url"].str.startswith(
        ("http://", "https://")
    )
]

print("\nIMAGE URL AUDIT")

print("Valid URL rows:", len(valid_urls))
print("Unique image URLs:", valid_urls["image_url"].nunique())
print(
    "Duplicate URL rows:",
    valid_urls["image_url"].duplicated().sum()
)


# --------------------------------------------------
# SAMPLE IMAGE AVAILABILITY
# --------------------------------------------------

print("\nChecking 60 sample image URLs...")

urls = (
    valid_urls["image_url"]
    .drop_duplicates()
    .sample(
        n=min(60, valid_urls["image_url"].nunique()),
        random_state=42
    )
    .tolist()
)


def check_url(url):

    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=(5, 12),
            stream=True
        )

        result = {
            "url": url,
            "status": response.status_code,
            "content_type": response.headers.get(
                "Content-Type", ""
            ),
        }

        result["available"] = (
            result["status"] == 200
            and result["content_type"].lower().startswith("image/")
        )

        response.close()

        return result

    except Exception as error:

        return {
            "url": url,
            "status": "ERROR",
            "content_type": "",
            "available": False,
            "error": str(error)[:150],
        }


with ThreadPoolExecutor(max_workers=8) as executor:
    checks = list(executor.map(check_url, urls))

checks_df = pd.DataFrame(checks)

print("\nIMAGE AVAILABILITY")

print(checks_df["status"].value_counts().to_string())

print(
    "Confirmed images:",
    checks_df["available"].sum(),
    "/",
    len(checks_df)
)


# --------------------------------------------------
# SAVE AUDIT
# --------------------------------------------------

checks_df.to_csv(
    OUTPUT_DIR / "image_url_sample_audit.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "dataset_metadata_audit.csv",
    index=False
)

print("\nAudit complete.")
print("Results saved to:", OUTPUT_DIR)
