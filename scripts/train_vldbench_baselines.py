from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets" / "processed" / "vldbench" / "embeddings"
RESULT_DIR = ROOT / "results" / "vldbench" / "baselines"

MANIFEST_PATH = DATA_DIR / "manifest.csv"
TEXT_PATH = DATA_DIR / "distilbert_text.npy"
IMAGE_PATH = DATA_DIR / "clip_image.npy"

RANDOM_STATE = 42
VALIDATION_FOLDS = 5

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading manifest and embeddings...")

df = pd.read_csv(MANIFEST_PATH)

text_embeddings = np.load(TEXT_PATH)
image_embeddings = np.load(IMAGE_PATH)

# Ensure embeddings correspond to manifest order.
df = df.sort_values("embedding_index").reset_index(drop=True)

assert len(df) == len(text_embeddings), "Text embedding count mismatch"
assert len(df) == len(image_embeddings), "Image embedding count mismatch"

assert np.array_equal(
    df["embedding_index"].to_numpy(),
    np.arange(len(df))
), "Embedding indices are not continuous or correctly ordered"

assert df["label"].notna().all()
assert set(df["label"].unique()).issubset({0, 1})

# Normalize arrays to float32.
text_embeddings = text_embeddings.astype(np.float32)
image_embeddings = image_embeddings.astype(np.float32)

# Fusion representation.
fusion_embeddings = np.concatenate(
    [text_embeddings, image_embeddings],
    axis=1
)

y = df["label"].to_numpy(dtype=np.int64)

train_mask = df["split"].eq("train").to_numpy()
test_mask = df["split"].eq("test").to_numpy()

train_indices = np.where(train_mask)[0]
test_indices = np.where(test_mask)[0]

print(f"Total records: {len(df)}")
print(f"Training records: {len(train_indices)}")
print(f"Testing records: {len(test_indices)}")

# Verify publisher isolation.
train_publishers = set(df.loc[train_mask, "publisher_group"])
test_publishers = set(df.loc[test_mask, "publisher_group"])

overlap = train_publishers.intersection(test_publishers)

print(f"Training publishers: {len(train_publishers)}")
print(f"Testing publishers: {len(test_publishers)}")
print(f"Publisher overlap: {len(overlap)}")

assert len(overlap) == 0, "Publisher leakage detected!"


# ============================================================
# PUBLISHER-DISJOINT VALIDATION SPLIT
# ============================================================

print("\nCreating publisher-disjoint validation split...")

y_train = y[train_indices]
groups_train = df.loc[train_mask, "publisher_group"].to_numpy()

splitter = StratifiedGroupKFold(
    n_splits=VALIDATION_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

inner_train_pos, val_pos = next(
    splitter.split(
        np.zeros(len(train_indices)),
        y_train,
        groups_train
    )
)

fit_indices = train_indices[inner_train_pos]
val_indices = train_indices[val_pos]

fit_publishers = set(df.iloc[fit_indices]["publisher_group"])
val_publishers = set(df.iloc[val_indices]["publisher_group"])

assert fit_publishers.isdisjoint(val_publishers)

print(f"Model-training records: {len(fit_indices)}")
print(f"Validation records: {len(val_indices)}")
print(f"Validation publishers: {len(val_publishers)}")


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            target_names=["Unlikely", "Likely"],
            output_dict=True,
            zero_division=0
        )
    }


# ============================================================
# EXPERIMENTS
# ============================================================

experiments = {
    "text_only": text_embeddings,
    "image_only": image_embeddings,
    "text_image_fusion": fusion_embeddings
}

all_results = {}

for experiment_name, features in experiments.items():

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment_name.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # PHASE 1: VALIDATION
    # --------------------------------------------------------

    X_fit = features[fit_indices]
    X_val = features[val_indices]

    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        solver="lbfgs",
        random_state=RANDOM_STATE
    )

    print("Training validation model...")

    model.fit(X_fit, y[fit_indices])

    val_predictions = model.predict(X_val)
    val_probabilities = model.predict_proba(X_val)[:, 1]

    validation_metrics = calculate_metrics(
        y[val_indices],
        val_predictions,
        val_probabilities
    )

    # --------------------------------------------------------
    # PHASE 2: FINAL TRAINING ON ALL TRAINING PUBLISHERS
    # --------------------------------------------------------

    print("Training final model on complete training split...")

    final_model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        solver="lbfgs",
        random_state=RANDOM_STATE
    )

    final_model.fit(
        features[train_indices],
        y[train_indices]
    )

    # --------------------------------------------------------
    # PHASE 3: HELD-OUT TEST EVALUATION
    # --------------------------------------------------------

    print("Evaluating on unseen publishers...")

    X_test = features[test_indices]

    test_predictions = final_model.predict(X_test)
    test_probabilities = final_model.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y[test_indices],
        test_predictions,
        test_probabilities
    )

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    predictions_df = df.iloc[test_indices][
        [
            "unique_id",
            "publisher_group",
            "label",
            "label_name"
        ]
    ].copy()

    predictions_df["predicted_label"] = test_predictions
    predictions_df["probability_likely"] = test_probabilities

    predictions_df.to_csv(
        RESULT_DIR / f"{experiment_name}_test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    all_results[experiment_name] = {
        "feature_dimensions": int(features.shape[1]),
        "validation": validation_metrics,
        "test": test_metrics
    }

    print("\nValidation results:")
    print(json.dumps(validation_metrics, indent=2))

    print("\nHeld-out test results:")
    print(json.dumps(test_metrics, indent=2))


# ============================================================
# SAVE COMBINED RESULTS
# ============================================================

results_path = RESULT_DIR / "baseline_results.json"

with open(results_path, "w", encoding="utf-8") as file:
    json.dump(all_results, file, indent=4)

summary = []

for name, result in all_results.items():

    metrics = result["test"]

    summary.append({
        "experiment": name,
        "dimensions": result["feature_dimensions"],
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "macro_f1": metrics["macro_f1"],
        "roc_auc": metrics["roc_auc"]
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULT_DIR / "baseline_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL BASELINE COMPARISON")
print("=" * 65)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nResults saved to:")
print(RESULT_DIR)

print("\nBaseline experiments completed.")
