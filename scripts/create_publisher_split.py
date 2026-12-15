
import hashlib
import json
from pathlib import Path

import pandas as pd
import tldextract
from datasets import load_dataset
from sklearn.model_selection import StratifiedGroupKFold


DATASET_NAME = "vector-institute/VLDBench"
RANDOM_STATES = 500
TARGET_TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"


def get_domain(url):
    if not isinstance(url, str):
        return None

    result = tldextract.extract(url)

    if not result.domain or not result.suffix:
        return None

    return f"{result.domain}.{result.suffix}".lower()


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    return " ".join(text.lower().split())


print("Loading VLDBench metadata...")

ds = load_dataset(DATASET_NAME, split="train")

# Images are not required for generating the split.
columns = [
    "unique_id",
    "outlet",
    "article_text",
    "source_url",
    "canonical_link",
    "multimodal_label",
]

df = ds.select_columns(columns).to_pandas()

print("Original records:", len(df))


# --------------------------------------------------
# 1. Remove exact duplicate article text
# --------------------------------------------------

df["article_hash"] = df["article_text"].apply(
    lambda x: hashlib.sha256(
        normalize_text(x).encode("utf-8")
    ).hexdigest()
)

duplicate_count = int(df["article_hash"].duplicated().sum())

df = df.drop_duplicates(
    subset=["article_hash"],
    keep="first"
).copy()

print("Duplicate articles removed:", duplicate_count)
print("Records after deduplication:", len(df))


# --------------------------------------------------
# 2. Normalize publisher domains
# --------------------------------------------------

df["publisher_group"] = df["source_url"].apply(get_domain)

df["canonical_domain"] = df["canonical_link"].apply(get_domain)

if df["publisher_group"].isna().any():
    raise ValueError("Some records have missing publisher domains.")

if df["canonical_domain"].isna().any():
    raise ValueError("Some records have invalid canonical domains.")


# --------------------------------------------------
# 3. Verify source and article domain consistency
# --------------------------------------------------

mismatch = df[
    df["publisher_group"] != df["canonical_domain"]
]

mismatch_count = len(mismatch)
mismatch_rate = mismatch_count / len(df)

print("\n--- DOMAIN CONSISTENCY ---")
print("Mismatched domains:", mismatch_count)
print(f"Mismatch rate: {mismatch_rate:.2%}")

if mismatch_count:
    print("\nExamples of mismatches:")
    print(
        mismatch[
            ["source_url", "canonical_link",
             "publisher_group", "canonical_domain"]
        ].head(15).to_string(index=False)
    )

# Stop if domain disagreement is substantial.
if mismatch_rate > 0.01:
    raise SystemExit(
        "\nSTOP: More than 1% domain mismatch. "
        "Review publisher mapping before splitting."
    )
# Exclude ambiguous cross-domain records from the
# primary publisher-held-out experiment.
df = df[
    df["publisher_group"] == df["canonical_domain"]
].copy()

print(
    "Records excluded due to domain mismatch:",
    mismatch_count
)

print(
    "Records retained for primary experiment:",
    len(df)
)

# --------------------------------------------------
# 4. Prepare labels and publisher groups
# --------------------------------------------------

df["label"] = df["multimodal_label"].astype(str)

if set(df["label"].unique()) != {"Likely", "Unlikely"}:
    raise ValueError("Unexpected label values found.")

print("\n--- PUBLISHER SUMMARY ---")
print("Unique publishers:", df["publisher_group"].nunique())

print(df["publisher_group"].value_counts().to_string())

global_positive_rate = (df["label"] == "Likely").mean()


# --------------------------------------------------
# 5. Search for a balanced publisher-held-out split
# --------------------------------------------------

print("\nSearching for a suitable publisher-held-out split...")

best_score = float("inf")
best_split = None
best_details = None

for seed in range(RANDOM_STATES):

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    for train_idx, test_idx in splitter.split(
        df["unique_id"],
        df["label"],
        groups=df["publisher_group"]
    ):

        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        train_publishers = set(train_df["publisher_group"])
        test_publishers = set(test_df["publisher_group"])

        # No publisher may occur in both partitions.
        if train_publishers.intersection(test_publishers):
            continue

        # Both labels must occur in both partitions.
        if (
            train_df["label"].nunique() != 2
            or test_df["label"].nunique() != 2
        ):
            continue

        test_fraction = len(test_df) / len(df)

        test_positive_rate = (
            test_df["label"] == "Likely"
        ).mean()

        # Prefer approximately 80:20 and similar label proportions.
        score = (
            abs(test_fraction - TARGET_TEST_SIZE)
            + 0.5 * abs(
                test_positive_rate - global_positive_rate
            )
        )

        if score < best_score:
            best_score = score
            best_split = (train_idx, test_idx)

            best_details = {
                "seed": seed,
                "test_fraction": test_fraction,
                "test_positive_rate": test_positive_rate,
            }


if best_split is None:
    raise RuntimeError(
        "No suitable split found. Review the publisher distribution."
    )


# --------------------------------------------------
# 6. Create final split
# --------------------------------------------------

train_idx, test_idx = best_split

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

train_df["split"] = "train"
test_df["split"] = "test"

split_df = pd.concat(
    [train_df, test_df],
    ignore_index=True
)

assert set(train_df["publisher_group"]).isdisjoint(
    set(test_df["publisher_group"])
)

assert len(split_df) == len(df)


# --------------------------------------------------
# 7. Save split and summary
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_columns = [
    "unique_id",
    "publisher_group",
    "label",
    "split",
]

split_path = OUTPUT_DIR / "vldbench_publisher_split.csv"

split_df[output_columns].to_csv(
    split_path,
    index=False
)

summary = {
    "dataset": DATASET_NAME,
    "original_records": int(len(ds)),
    "deduplicated_records": int(len(df)),
    "duplicate_articles_removed": duplicate_count,
    "publisher_count": int(df["publisher_group"].nunique()),
    "domain_mismatches": mismatch_count,
    "domain_mismatch_rate": mismatch_rate,
    "train_records": int(len(train_df)),
    "test_records": int(len(test_df)),
    "train_publishers": sorted(train_df["publisher_group"].unique().tolist()),
    "test_publishers": sorted(test_df["publisher_group"].unique().tolist()),
    "train_label_distribution": train_df["label"].value_counts().to_dict(),
    "test_label_distribution": test_df["label"].value_counts().to_dict(),
    "random_state": best_details["seed"],
    "test_fraction": best_details["test_fraction"],
    "test_positive_rate": best_details["test_positive_rate"],
}

summary_path = OUTPUT_DIR / "vldbench_publisher_split_summary.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 8. Final verification
# --------------------------------------------------

print("\n========== FINAL SPLIT REPORT ==========")

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nTraining publishers:")
print(sorted(train_df["publisher_group"].unique()))

print("\nUnseen testing publishers:")
print(sorted(test_df["publisher_group"].unique()))

print("\nTraining label distribution:")
print(train_df["label"].value_counts())

print("\nTesting label distribution:")
print(test_df["label"].value_counts())

print("\nPublisher overlap:",
      len(
          set(train_df["publisher_group"])
          & set(test_df["publisher_group"])
      )
)

print("\nSaved files:")
print(split_path)
print(summary_path)

print("\nPUBLISHER-HELD-OUT SPLIT CREATED SUCCESSFULLY.")
