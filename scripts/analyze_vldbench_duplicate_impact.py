from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = ROOT / "results" / "vldbench" / "image_audit"
RESULT_DIR = ROOT / "results" / "vldbench" / "baselines"

OUTPUT_DIR = AUDIT_DIR / "impact_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

duplicates = pd.read_csv(
    AUDIT_DIR / "duplicate_image_records.csv"
)

predictions = pd.read_csv(
    RESULT_DIR / "image_only_test_predictions.csv"
)

# Keep only test-set duplicate records.
test_duplicates = duplicates[
    duplicates["split"] == "test"
].copy()

# --------------------------------------------------
# ALIGN PREDICTIONS
# --------------------------------------------------

test_duplicates = test_duplicates.merge(
    predictions[
        [
            "unique_id",
            "predicted_label",
            "probability_likely"
        ]
    ],
    on="unique_id",
    how="left",
    validate="one_to_one"
)

assert test_duplicates["predicted_label"].notna().all()

# --------------------------------------------------
# GROUP BY EXACT IMAGE
# --------------------------------------------------

group_results = []

for image_hash, group in test_duplicates.groupby("image_hash"):

    labels = group["label"].to_numpy()
    predictions_array = group["predicted_label"].to_numpy()

    label_counts = group["label"].value_counts()

    majority_count = int(label_counts.max())

    # Best possible accuracy if every occurrence
    # of an identical image receives one prediction.
    majority_accuracy = majority_count / len(group)

    group_results.append({
        "image_hash": image_hash,
        "records": len(group),
        "unique_labels": group["label"].nunique(),
        "unique_predictions": group["predicted_label"].nunique(),
        "majority_label_accuracy": majority_accuracy,
        "actual_accuracy": accuracy_score(
            labels,
            predictions_array
        ),
        "publisher": group["publisher"].iloc[0],
        "label_entropy": -sum(
            (count / len(group)) *
            np.log2(count / len(group))
            for count in label_counts
        )
    })

group_df = pd.DataFrame(group_results)

# --------------------------------------------------
# TEST RECORD PARTITION
# --------------------------------------------------

duplicate_ids = set(test_duplicates["unique_id"])

all_test = predictions.copy()

all_test["is_duplicate_image"] = (
    all_test["unique_id"].isin(duplicate_ids)
)

duplicate_test = all_test[
    all_test["is_duplicate_image"]
]

unique_test = all_test[
    ~all_test["is_duplicate_image"]
]


def evaluate_subset(data):

    if len(data) == 0:
        return {}

    y_true = data["label"].to_numpy()
    y_pred = data["predicted_label"].to_numpy()
    y_prob = data["probability_likely"].to_numpy()

    return {
        "records": int(len(data)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ) if len(np.unique(y_true)) == 2 else None
    }


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("DUPLICATE IMAGE IMPACT ANALYSIS")
print("=" * 70)

print("Total test records:", len(all_test))
print("Test records with duplicated images:", len(duplicate_test))
print("Test records with unique images:", len(unique_test))

print(
    "Duplicated test image groups:",
    len(group_df)
)

print(
    "Conflicting-label test image groups:",
    int((group_df["unique_labels"] > 1).sum())
)

print(
    "Groups with consistent model predictions:",
    int((group_df["unique_predictions"] == 1).sum())
)

print(
    "Groups with inconsistent model predictions:",
    int((group_df["unique_predictions"] > 1).sum())
)

print("\nIMAGE-ONLY MODEL PERFORMANCE")

print("\nDuplicated-image records:")
print(evaluate_subset(duplicate_test))

print("\nUnique-image records:")
print(evaluate_subset(unique_test))

# --------------------------------------------------
# GROUP-LEVEL ANALYSIS
# --------------------------------------------------

if len(group_df):

    print("\nDUPLICATED IMAGE GROUP ANALYSIS")

    print(
        "Mean majority-label accuracy:",
        round(group_df["majority_label_accuracy"].mean(), 4)
    )

    print(
        "Mean actual model accuracy:",
        round(group_df["actual_accuracy"].mean(), 4)
    )

    print(
        "Mean label entropy:",
        round(group_df["label_entropy"].mean(), 4)
    )

    print("\nLargest conflicting test image groups:")

    print(
        group_df[
            group_df["unique_labels"] > 1
        ].sort_values(
            "records",
            ascending=False
        ).head(20).to_string(index=False)
    )

# --------------------------------------------------
# SAVE
# --------------------------------------------------

group_df.to_csv(
    OUTPUT_DIR / "duplicate_group_impact.csv",
    index=False
)

duplicate_test.to_csv(
    OUTPUT_DIR / "duplicate_image_predictions.csv",
    index=False
)

summary = {
    "total_test_records": len(all_test),
    "duplicate_test_records": len(duplicate_test),
    "unique_test_records": len(unique_test),
    "duplicate_test_groups": len(group_df),
    "conflicting_label_groups": int(
        (group_df["unique_labels"] > 1).sum()
    ),
    "duplicate_subset_performance": evaluate_subset(
        duplicate_test
    ),
    "unique_subset_performance": evaluate_subset(
        unique_test
    )
}

pd.Series(summary).to_json(
    OUTPUT_DIR / "duplicate_impact_summary.json",
    indent=4
)

print("\nSaved results to:")
print(OUTPUT_DIR)