
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

CSV_PATH = Path(
    r"D:\Factly-2.0\datasets\external\sifting_truth\DATASET.csv"
)

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

# Derive publisher hostname from article URL
def get_publisher(url):
    if pd.isna(url):
        return "MISSING"

    try:
        host = urlparse(str(url)).netloc.lower()
        return host.removeprefix("www.") if host else "INVALID"
    except Exception:
        return "INVALID"


df["publisher_domain"] = df["Article_url"].apply(get_publisher)

print("\n========== LABEL DISTRIBUTION ==========")
print(df["Results"].value_counts(dropna=False))

print("\n========== PUBLISHER DISTRIBUTION ==========")
print(df["publisher_domain"].value_counts(dropna=False).head(30))

print("\n========== LABEL x PUBLISHER ==========")
cross = pd.crosstab(
    df["publisher_domain"],
    df["Results"],
    margins=True
)
print(cross.to_string())

print("\n========== PUBLISHER LABEL PROPORTIONS ==========")
proportions = pd.crosstab(
    df["publisher_domain"],
    df["Results"],
    normalize="index"
).round(3)
print(proportions.to_string())

print("\n========== MISSING VALUES ==========")
print(
    df[
        ["Title", "News_description", "Image_link",
         "Results", "Article_url", "emotion", "sentiment"]
    ].isna().sum()
)

print("\n========== UNIQUE VALUE COUNTS ==========")
for col in ["Category", "emotion", "sentiment", "main_news"]:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False).head(20))

print("\n========== INDEX CHECK ==========")
print("Unnamed: 0 unique:", df["Unnamed: 0"].nunique())
print("Total rows:", len(df))

print("\n========== COMPLETE ==========")
