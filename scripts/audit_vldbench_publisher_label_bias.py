
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import chi2_contingency
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_DIR = (
    ROOT / "datasets" / "processed" / "vldbench" / "embeddings"
)

HASH_FILE = (
    ROOT / "results" / "vldbench" / "image_audit"
    / "image_hash_inventory.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "vldbench" / "publisher_label_bias"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
SMOOTHING_ALPHA = 10


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading manifest and image hash inventory...")

manifest = pd.read_csv(EMBEDDING_DIR / "manifest.csv")
hashes = pd.read_csv(HASH_FILE)

required_manifest = {
    "unique_id", "publisher_group", "label", "split"
}
required_hashes = {"unique_id", "image_hash"}

if not required_manifest.issubset(manifest.columns):
    raise ValueError(
        f"Manifest missing columns: "
        f"{required_manifest - set(manifest.columns)}"
    )

if not required_hashes.issubset(hashes.columns):
    raise ValueError(
        f"Hash inventory missing columns: "
        f"{required_hashes - set(hashes.columns)}"
    )

hashes = hashes[["unique_id", "image_hash"]].drop_duplicates(
    subset=["unique_id"]
)

df = manifest.merge(
    hashes,
    on="unique_id",
    how="inner",
    validate="one_to_one"
)

# Main publisher-held-out training partition only.
df = df[df["split"] == "train"].copy()

df = df.dropna(
    subset=["publisher_group", "label", "image_hash"]
)

df["publisher_group"] = df["publisher_group"].astype(str)
df["label"] = df["label"].astype(str)

print("Training records:", len(df))
print("Publishers:", df["publisher_group"].nunique())
print("Unique image hashes:", df["image_hash"].nunique())

classes = sorted(df["label"].unique())

if set(classes) != {"0", "1"}:
    raise ValueError(
        f"Expected binary labels '0' and '1', found: {classes}"
    )

# Confirmed dataset mapping:
# 1 = Likely
# 0 = Unlikely

df["y"] = df["label"].astype(int)


# --------------------------------------------------
# 1. PUBLISHER-LABEL DISTRIBUTION
# --------------------------------------------------

print("\n" + "=" * 65)
print("PUBLISHER-LABEL DISTRIBUTION")
print("=" * 65)

distribution = pd.crosstab(
    df["publisher_group"],
    df["label"]
)

distribution["total"] = distribution.sum(axis=1)

distribution["likely_rate"] = (
    distribution["1"] / distribution["total"]
)

distribution["unlikely_rate"] = (
    distribution["0"] / distribution["total"]
)

distribution = distribution.sort_values(
    "total", ascending=False
)

print(distribution.round(4).to_string())

distribution.to_csv(
    OUTPUT_DIR / "publisher_label_distribution.csv"
)

# Chi-square association test.
contingency = pd.crosstab(
    df["publisher_group"],
    df["label"]
)

chi2, p_value, dof, expected = chi2_contingency(contingency)

n = contingency.to_numpy().sum()
min_dimension = min(contingency.shape) - 1

cramers_v = np.sqrt(
    chi2 / (n * min_dimension)
) if min_dimension > 0 else np.nan

print("\nChi-square:", round(chi2, 4))
print("Degrees of freedom:", dof)
print("P-value:", p_value)
print("Cramer's V:", round(cramers_v, 4))

print(
    "\nNote: A significant association does not establish "
    "that publisher identity causes the labels."
)


# --------------------------------------------------
# 2. PUBLISHER-ONLY BASELINE
# --------------------------------------------------

print("\n" + "=" * 65)
print("PUBLISHER-ONLY CROSS-VALIDATION")
print("=" * 65)

# Group by exact image hash to prevent the same image
# appearing in both training and validation folds.

X = df["publisher_group"].to_numpy()
y = df["y"].to_numpy()
groups = df["image_hash"].to_numpy()

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=42
)

publisher_predictions = np.zeros(len(df))
global_predictions = np.zeros(len(df))

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    global_rate = train_df["y"].mean()

    # Publisher-specific smoothed probability:
    # (publisher positives + alpha * global rate)
    # / (publisher records + alpha)

    publisher_stats = train_df.groupby(
        "publisher_group"
    )["y"].agg(["sum", "count"])

    probabilities = []

    for publisher in val_df["publisher_group"]:

        if publisher in publisher_stats.index:
            stats = publisher_stats.loc[publisher]

            probability = (
                stats["sum"]
                + SMOOTHING_ALPHA * global_rate
            ) / (
                stats["count"] + SMOOTHING_ALPHA
            )

        else:
            probability = global_rate

        probabilities.append(probability)

    publisher_predictions[val_idx] = probabilities
    global_predictions[val_idx] = global_rate

    print(
        f"Fold {fold}: "
        f"train={len(train_idx)}, "
        f"validation={len(val_idx)}, "
        f"global Likely rate={global_rate:.4f}"
    )


# --------------------------------------------------
# 3. EVALUATION
# --------------------------------------------------

def evaluate(name, probabilities):

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y, predictions)
    balanced = balanced_accuracy_score(y, predictions)

    macro_f1 = f1_score(
        y, predictions, average="macro", zero_division=0
    )

    try:
        auc = roc_auc_score(y, probabilities)
    except ValueError:
        auc = np.nan

    return {
        "model": name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1,
        "roc_auc": auc,
    }


results = pd.DataFrame([
    evaluate("Global label prior", global_predictions),
    evaluate("Publisher-only prior", publisher_predictions),
])

print("\n" + "=" * 65)
print("BASELINE COMPARISON")
print("=" * 65)

print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "publisher_only_baseline.csv",
    index=False
)


# --------------------------------------------------
# 4. SAVE OUT-OF-FOLD PREDICTIONS
# --------------------------------------------------

predictions_df = df[
    ["unique_id", "publisher_group", "label", "image_hash"]
].copy()

predictions_df["publisher_probability_likely"] = (
    publisher_predictions
)

predictions_df["global_probability_likely"] = (
    global_predictions
)

predictions_df["publisher_prediction"] = np.where(
    publisher_predictions >= 0.5,
    "Likely",
    "Unlikely"
)

predictions_df.to_csv(
    OUTPUT_DIR / "publisher_only_oof_predictions.csv",
    index=False
)

print("\nSaved results to:")
print(OUTPUT_DIR)
