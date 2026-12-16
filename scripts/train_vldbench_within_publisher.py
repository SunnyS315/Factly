
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

EMBED_DIR = (
    ROOT / "datasets" / "processed" / "vldbench" / "embeddings"
)

HASH_FILE = (
    ROOT / "results" / "vldbench" / "image_audit"
    / "image_hash_inventory.csv"
)

OUT_DIR = (
    ROOT / "results" / "vldbench" / "within_publisher"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading manifest, hashes and embeddings...")

manifest = pd.read_csv(EMBED_DIR / "manifest.csv")
hashes = pd.read_csv(HASH_FILE)

df = manifest.merge(
    hashes[["unique_id", "image_hash"]].drop_duplicates(
        "unique_id"
    ),
    on="unique_id",
    how="inner",
    validate="one_to_one"
)

# Only use the original training publishers.
df = df[df["split"] == "train"].copy()

df = df.dropna(
    subset=["publisher_group", "label", "image_hash"]
).reset_index(drop=True)

df["publisher_group"] = df["publisher_group"].astype(str)
df["label"] = df["label"].astype(int)

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Labels must be binary 0/1.")

print("Records:", len(df))
print("Publishers:", df["publisher_group"].nunique())


# --------------------------------------------------
# LOAD EMBEDDINGS
# --------------------------------------------------

text_embeddings = np.load(
    EMBED_DIR / "distilbert_text.npy",
    mmap_mode="r"
)

image_embeddings = np.load(
    EMBED_DIR / "clip_image.npy",
    mmap_mode="r"
)

indices = df["embedding_index"].to_numpy()

X_text = np.asarray(text_embeddings[indices], dtype=np.float32)
X_image = np.asarray(image_embeddings[indices], dtype=np.float32)
X_fusion = np.concatenate([X_text, X_image], axis=1)

y = df["label"].to_numpy()


# --------------------------------------------------
# SPLIT WITHIN EACH PUBLISHER
# Keep exact duplicate images in one partition.
# --------------------------------------------------

print("\nCreating publisher-stratified split...")

df["split_group"] = (
    df["publisher_group"] + "__" + df["image_hash"].astype(str)
)

train_indices = []
test_indices = []

for publisher, group_df in df.groupby("publisher_group"):

    local_indices = group_df.index.to_numpy()
    local_y = y[local_indices]

    # Each exact image hash remains in one partition.
    image_groups = group_df["image_hash"].to_numpy()

    unique_groups = pd.Series(image_groups).unique()

    # Stratified splitting is performed at the unique-image
    # level using the majority label for each image group.
    group_table = group_df.groupby("image_hash")["label"].agg(
        ["mean", "size"]
    )

    group_labels = (
        group_table["mean"] >= 0.5
    ).astype(int).to_numpy()

    group_names = group_table.index.to_numpy()

    # Avoid unstable splits for very small publishers.
    if (
        len(group_names) < 10
        or len(np.unique(group_labels)) < 2
        or min(np.bincount(group_labels)) < 2
    ):
        raise ValueError(
            f"Publisher {publisher} has insufficient "
            "group-level label support for stratification."
        )

    train_groups, test_groups = train_test_split(
        group_names,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=group_labels
    )

    train_mask = np.isin(image_groups, train_groups)
    test_mask = np.isin(image_groups, test_groups)

    train_indices.extend(local_indices[train_mask])
    test_indices.extend(local_indices[test_mask])


train_indices = np.array(sorted(train_indices))
test_indices = np.array(sorted(test_indices))

assert len(set(train_indices) & set(test_indices)) == 0

train_hashes = set(df.iloc[train_indices]["image_hash"])
test_hashes = set(df.iloc[test_indices]["image_hash"])

assert len(train_hashes & test_hashes) == 0

print("Train records:", len(train_indices))
print("Test records:", len(test_indices))
print("Train/test image overlap:", len(train_hashes & test_hashes))

# Verify publisher coverage.
train_publishers = set(df.iloc[train_indices]["publisher_group"])
test_publishers = set(df.iloc[test_indices]["publisher_group"])

assert train_publishers == test_publishers

print("Publishers in both partitions:", len(train_publishers))


# --------------------------------------------------
# SAVE SPLIT
# --------------------------------------------------

split_df = df[
    ["unique_id", "publisher_group", "label", "image_hash"]
].copy()

split_df["evaluation_split"] = "test"
split_df.loc[train_indices, "evaluation_split"] = "train"

split_df.to_csv(
    OUT_DIR / "within_publisher_split.csv",
    index=False
)


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

models = {
    "text_only": X_text,
    "image_only": X_image,
    "fusion": X_fusion,
}

results = []
prediction_frames = {}

for model_name, X in models.items():

    print("\n" + "=" * 65)
    print(model_name.upper())
    print("=" * 65)

    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight=None,
        random_state=SEED
    )

    model.fit(X[train_indices], y[train_indices])

    probabilities = model.predict_proba(
        X[test_indices]
    )[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    y_test = y[test_indices]

    accuracy = accuracy_score(y_test, predictions)

    balanced = balanced_accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    print("Accuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Unlikely", "Likely"],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1,
        "roc_auc": auc,
    })

    prediction_frames[model_name] = pd.DataFrame({
        "row_index": test_indices,
        "unique_id": df.iloc[test_indices]["unique_id"].to_numpy(),
        "publisher_group": df.iloc[test_indices][
            "publisher_group"
        ].to_numpy(),
        "label": y_test,
        "probability_likely": probabilities,
        "prediction": predictions,
    })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("WITHIN-PUBLISHER MODEL COMPARISON")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    OUT_DIR / "within_publisher_results.csv",
    index=False
)

for model_name, frame in prediction_frames.items():
    frame.to_csv(
        OUT_DIR / f"{model_name}_predictions.csv",
        index=False
    )

print("\nSaved results to:")
print(OUT_DIR)
