
from pathlib import Path
import pandas as pd

ROOT = Path("datasets/raw/fakeddit")

SPLITS = {
    "train": ROOT / "multimodal_train.tsv",
    "validation": ROOT / "multimodal_validate.tsv",
    "test": ROOT / "multimodal_test_public.tsv",
}


def analyze_split(name, path):
    print(f"\n{'=' * 65}")
    print(f" {name.upper()} SPLIT")
    print(f"{'=' * 65}")

    if not path.exists():
        print(f"Missing: {path}")
        return None

    df = pd.read_csv(path, sep="\t")

    print(f"Total records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\n--- IMAGE AVAILABILITY ---")
    print(df["hasImage"].value_counts(dropna=False).to_string())

    print("\n--- IMAGE URL STATUS ---")
    print("Missing URLs:", df["image_url"].isna().sum())
    print("Empty URLs:", (df["image_url"].fillna("").str.strip() == "").sum())
    print("HTTP URLs:", df["image_url"].fillna("").str.startswith("http").sum())

    print("\n--- LABEL DISTRIBUTION ---")

    for column in ["2_way_label", "3_way_label", "6_way_label"]:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).sort_index().to_string())

    print("\n--- DUPLICATE IDENTIFIERS ---")
    print("Duplicate IDs:", df["id"].duplicated().sum())

    print("\n--- SUBREDDIT DISTRIBUTION (TOP 10) ---")
    print(df["subreddit"].value_counts().head(10).to_string())

    print("\n--- IMAGE DOMAIN DISTRIBUTION (TOP 10) ---")
    print(df["domain"].value_counts().head(10).to_string())

    valid = df[
        df["hasImage"].eq(True)
        & df["image_url"].notna()
        & df["image_url"].astype(str).str.startswith("http")
    ]

    print("\n--- POTENTIAL IMAGE SAMPLES ---")
    print(f"Records with hasImage=True and HTTP URL: {len(valid):,}")
    print(valid[["id", "image_url", "2_way_label"]].head(5).to_string(index=False))

    return df


def main():
    print("\n========== FAKEDDIT DETAILED ANALYSIS ==========")

    frames = {}

    for name, path in SPLITS.items():
        df = analyze_split(name, path)
        if df is not None:
            frames[name] = df

    if len(frames) == 3:
        print("\n========== CROSS-SPLIT CHECK ==========")

        for name, df in frames.items():
            print(f"{name}: {len(df):,} records")

        ids = {
            name: set(df["id"].dropna().astype(str))
            for name, df in frames.items()
        }

        print("Train-validation ID overlap:",
              len(ids["train"] & ids["validation"]))

        print("Train-test ID overlap:",
              len(ids["train"] & ids["test"]))

        print("Validation-test ID overlap:",
              len(ids["validation"] & ids["test"]))

    print("\n========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
