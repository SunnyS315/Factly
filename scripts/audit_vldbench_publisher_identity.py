from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "vldbench" / "embeddings"
)

AUDIT_DIR = (
    ROOT / "results" / "vldbench"
    / "image_audit"
)

OUTPUT_DIR = (
    ROOT / "results" / "vldbench"
    / "publisher_identity"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading embeddings and metadata...")

manifest = pd.read_csv(
    DATA_DIR / "manifest.csv"
)

image_inventory = pd.read_csv(
    AUDIT_DIR / "image_hash_inventory.csv"
)

text_embeddings = np.load(
    DATA_DIR / "distilbert_text.npy"
)

image_embeddings = np.load(
    DATA_DIR / "clip_image.npy"
)

manifest = manifest.sort_values(
    "embedding_index"
).reset_index(drop=True)

assert len(manifest) == len(text_embeddings)
assert len(manifest) == len(image_embeddings)

assert manifest["unique_id"].is_unique
assert image_inventory["unique_id"].is_unique

df = manifest.merge(
    image_inventory[
        ["unique_id", "image_hash"]
    ],
    on="unique_id",
    how="inner",
    validate="one_to_one"
)

assert len(df) == len(manifest)

# --------------------------------------------------
# REMOVE CROSS-PUBLISHER EXACT IMAGE DUPLICATES
# --------------------------------------------------

print("\nChecking image hashes...")

publisher_counts = df.groupby(
    "image_hash"
)["publisher_group"].nunique()

valid_hashes = publisher_counts[
    publisher_counts == 1
].index

df = df[
    df["image_hash"].isin(valid_hashes)
].copy()

# Keep only one record for each exact image.
df = df.drop_duplicates(
    subset="image_hash",
    keep="first"
).reset_index(drop=True)

print("Unique exact images:", len(df))

# --------------------------------------------------
# SELECT SUFFICIENTLY REPRESENTED PUBLISHERS
# --------------------------------------------------

publisher_counts = df["publisher_group"].value_counts()

eligible_publishers = publisher_counts[
    publisher_counts >= 100
].index

df = df[
    df["publisher_group"].isin(eligible_publishers)
].reset_index(drop=True)

print("Eligible publishers:", len(eligible_publishers))

print("\nPublisher distribution:")
print(df["publisher_group"].value_counts().to_string())

# Retrieve embedding rows using the original indices.
indices = df["embedding_index"].to_numpy()

X_text = text_embeddings[indices]
X_image = image_embeddings[indices]

y = df["publisher_group"].to_numpy()

# --------------------------------------------------
# RANDOM STRATIFIED DIAGNOSTIC SPLIT
# --------------------------------------------------

indices_all = np.arange(len(df))

train_idx, test_idx = train_test_split(
    indices_all,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_train = y[train_idx]
y_test = y[test_idx]

# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

def evaluate_publisher_prediction(
    name,
    embeddings
):

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(
        embeddings[train_idx],
        y_train
    )

    predictions = model.predict(
        embeddings[test_idx]
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification report:")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    return {
        "model": name,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(macro_f1),
        "publisher_count": int(len(eligible_publishers)),
        "training_records": int(len(train_idx)),
        "test_records": int(len(test_idx)),
        "classification_report": report
    }


# --------------------------------------------------
# EXPERIMENTS
# --------------------------------------------------

results = []

results.append(
    evaluate_publisher_prediction(
        "DistilBERT text embeddings",
        X_text
    )
)

results.append(
    evaluate_publisher_prediction(
        "CLIP image embeddings",
        X_image
    )
)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

summary = pd.DataFrame([
    {
        "model": r["model"],
        "accuracy": r["accuracy"],
        "balanced_accuracy": r["balanced_accuracy"],
        "macro_f1": r["macro_f1"]
    }
    for r in results
])

summary.to_csv(
    OUTPUT_DIR / "publisher_identity_comparison.csv",
    index=False
)

import json

with open(
    OUTPUT_DIR / "publisher_identity_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 65)
print("PUBLISHER IDENTITY COMPARISON")
print("=" * 65)

print(summary.to_string(index=False))

print("\nSaved results to:")
print(OUTPUT_DIR)