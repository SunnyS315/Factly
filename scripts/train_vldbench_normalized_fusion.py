
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]

EMBED_DIR = ROOT / "datasets/processed/vldbench/embeddings"

WITHIN_DIR = ROOT / "results/vldbench/within_publisher"

OUT_DIR = ROOT / "results/vldbench/normalized_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD EMBEDDINGS
# --------------------------------------------------

print("Loading embeddings...")

manifest = pd.read_csv(EMBED_DIR / "manifest.csv")

text_all = np.load(
    EMBED_DIR / "distilbert_text.npy",
    mmap_mode="r"
)

image_all = np.load(
    EMBED_DIR / "clip_image.npy",
    mmap_mode="r"
)

# Normalize each modality independently.
print("Normalizing text embeddings...")
text_all = normalize(
    np.asarray(text_all, dtype=np.float32),
    norm="l2"
)

print("Normalizing image embeddings...")
image_all = normalize(
    np.asarray(image_all, dtype=np.float32),
    norm="l2"
)

fusion_all = np.concatenate(
    [text_all, image_all],
    axis=1
)

print("Text shape:", text_all.shape)
print("Image shape:", image_all.shape)
print("Fusion shape:", fusion_all.shape)


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_split(name, train_idx, test_idx, labels):

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    y_train = labels[train_idx]
    y_test = labels[test_idx]

    models = {
        "normalized_text": text_all,
        "normalized_image": image_all,
        "normalized_fusion": fusion_all,
    }

    results = []

    for model_name, X in models.items():

        model = LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42
        )

        model.fit(X[train_idx], y_train)

        probabilities = model.predict_proba(
            X[test_idx]
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        metrics = {
            "evaluation": name,
            "model": model_name,
            "accuracy": accuracy_score(
                y_test, predictions
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "macro_f1": f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
        }

        results.append(metrics)

        print(
            f"\n{model_name}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Macro F1={metrics['macro_f1']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    return results


# --------------------------------------------------
# 1. WITHIN-PUBLISHER SPLIT
# --------------------------------------------------

print("\nLoading existing within-publisher split...")

within_split = pd.read_csv(
    WITHIN_DIR / "within_publisher_split.csv"
)

# Align rows using unique_id.
within_df = manifest.merge(
    within_split[
        ["unique_id", "evaluation_split"]
    ],
    on="unique_id",
    how="inner",
    validate="one_to_one"
)

within_df = within_df.sort_values(
    "embedding_index"
).reset_index(drop=True)

# All arrays are indexed by embedding_index.
within_indices = within_df["embedding_index"].to_numpy()

within_train = within_indices[
    within_df["evaluation_split"].to_numpy() == "train"
]

within_test = within_indices[
    within_df["evaluation_split"].to_numpy() == "test"
]

within_labels = np.zeros(len(manifest), dtype=int)

within_labels[
    manifest["embedding_index"].to_numpy()
] = manifest["label"].astype(int).to_numpy()

within_results = evaluate_split(
    "within_publisher",
    within_train,
    within_test,
    within_labels
)


# --------------------------------------------------
# 2. UNSEEN-PUBLISHER SPLIT
# --------------------------------------------------

print("\nLoading original publisher-held-out split...")

train_idx = manifest.loc[
    manifest["split"] == "train",
    "embedding_index"
].to_numpy()

test_idx = manifest.loc[
    manifest["split"] == "test",
    "embedding_index"
].to_numpy()

labels = np.zeros(len(manifest), dtype=int)

labels[
    manifest["embedding_index"].to_numpy()
] = manifest["label"].astype(int).to_numpy()

unseen_results = evaluate_split(
    "unseen_publishers",
    train_idx,
    test_idx,
    labels
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame(
    within_results + unseen_results
)

print("\n" + "=" * 65)
print("FINAL NORMALIZED MODEL COMPARISON")
print("=" * 65)

print(results.round(4).to_string(index=False))

results.to_csv(
    OUT_DIR / "normalized_fusion_results.csv",
    index=False
)

print("\nSaved to:", OUT_DIR)
