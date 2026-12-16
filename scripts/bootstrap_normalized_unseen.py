
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]

EMBED_DIR = ROOT / "datasets/processed/vldbench/embeddings"

OUT_DIR = ROOT / "results/vldbench/normalized_fusion/bootstrap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 3000
SEED = 42


# --------------------------------------------------
# LOAD
# --------------------------------------------------

print("Loading manifest and embeddings...")

df = pd.read_csv(EMBED_DIR / "manifest.csv")

text = np.load(EMBED_DIR / "distilbert_text.npy")
image = np.load(EMBED_DIR / "clip_image.npy")

text = normalize(text.astype(np.float32))
image = normalize(image.astype(np.float32))

fusion = np.concatenate([text, image], axis=1)

indices = df["embedding_index"].to_numpy()
labels = df["label"].astype(int).to_numpy()
publishers = df["publisher_group"].astype(str).to_numpy()
splits = df["split"].to_numpy()

train_idx = indices[splits == "train"]
test_idx = indices[splits == "test"]

y = np.zeros(len(df), dtype=int)
y[indices] = labels

publisher_array = np.empty(len(df), dtype=object)
publisher_array[indices] = publishers


# --------------------------------------------------
# TRAIN IMAGE AND FUSION MODELS
# --------------------------------------------------

print("Training normalized image and fusion models...")

models = {
    "image": image,
    "fusion": fusion,
}

predictions = {}

for name, X in models.items():

    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    )

    model.fit(X[train_idx], y[train_idx])

    predictions[name] = model.predict_proba(
        X[test_idx]
    )[:, 1]

    print(f"{name} model trained.")


# --------------------------------------------------
# TEST DATA
# --------------------------------------------------

test_df = pd.DataFrame({
    "unique_id": df.iloc[
        np.argsort(indices)
    ]["unique_id"].to_numpy()[test_idx],
    "publisher": publisher_array[test_idx],
    "label": y[test_idx],
    "image_prob": predictions["image"],
    "fusion_prob": predictions["fusion"],
})

# Save aligned predictions.
test_df.to_csv(
    OUT_DIR / "normalized_unseen_predictions.csv",
    index=False
)

print("Test records:", len(test_df))
print("Test publishers:", test_df["publisher"].nunique())


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def metrics(frame, column):

    truth = frame["label"].to_numpy()
    prob = frame[column].to_numpy()
    pred = (prob >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(truth, pred),
        "macro_f1": f1_score(
            truth, pred,
            average="macro",
            zero_division=0
        ),
        "roc_auc": roc_auc_score(truth, prob),
    }


print("\nOriginal test metrics:")

for name in ["image_prob", "fusion_prob"]:
    print(name, metrics(test_df, name))


# --------------------------------------------------
# PUBLISHER-CLUSTER BOOTSTRAP
# --------------------------------------------------

print("\nRunning publisher-cluster bootstrap...")

rng = np.random.default_rng(SEED)

unique_publishers = test_df["publisher"].unique()

publisher_frames = {
    p: test_df[
        test_df["publisher"] == p
    ].reset_index(drop=True)
    for p in unique_publishers
}

differences = {
    "accuracy": [],
    "macro_f1": [],
    "roc_auc": [],
}

for i in range(N_BOOTSTRAPS):

    sampled = rng.choice(
        unique_publishers,
        size=len(unique_publishers),
        replace=True
    )

    sample = pd.concat(
        [publisher_frames[p] for p in sampled],
        ignore_index=True
    )

    image_metrics = metrics(sample, "image_prob")
    fusion_metrics = metrics(sample, "fusion_prob")

    for metric in differences:
        differences[metric].append(
            fusion_metrics[metric] - image_metrics[metric]
        )

    if (i + 1) % 500 == 0:
        print(f"Completed {i + 1}/{N_BOOTSTRAPS}")


# --------------------------------------------------
# CONFIDENCE INTERVALS
# --------------------------------------------------

rows = []

for metric, values in differences.items():

    values = np.asarray(values)

    lower, upper = np.percentile(
        values, [2.5, 97.5]
    )

    rows.append({
        "metric": metric,
        "mean_difference": values.mean(),
        "ci_lower": lower,
        "ci_upper": upper,
        "fraction_positive": (values > 0).mean(),
    })

result = pd.DataFrame(rows)

print("\nNORMALIZED FUSION MINUS IMAGE-ONLY")
print(result.round(5).to_string(index=False))

result.to_csv(
    OUT_DIR / "normalized_unseen_bootstrap.csv",
    index=False
)

print("\nSaved to:", OUT_DIR)
