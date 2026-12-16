from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results" / "vldbench" / "baselines"

BOOTSTRAPS = 3000
RANDOM_STATE = 42

# ---------------------------------------------------------
# LOAD AND ALIGN PREDICTIONS
# ---------------------------------------------------------

image = pd.read_csv(
    RESULT_DIR / "image_only_test_predictions.csv"
)

fusion = pd.read_csv(
    RESULT_DIR / "text_image_fusion_test_predictions.csv"
)

columns = [
    "unique_id",
    "publisher_group",
    "label"
]

df = image[columns + [
    "predicted_label",
    "probability_likely"
]].merge(
    fusion[columns + [
        "predicted_label",
        "probability_likely"
    ]],
    on="unique_id",
    suffixes=("_image", "_fusion"),
    validate="one_to_one"
)

assert len(df) == len(image) == len(fusion)
assert (df["label_image"] == df["label_fusion"]).all()
assert (
    df["publisher_group_image"]
    == df["publisher_group_fusion"]
).all()

df = df.rename(columns={
    "publisher_group_image": "publisher",
    "label_image": "label",
    "predicted_label_image": "image_prediction",
    "probability_likely_image": "image_probability",
    "predicted_label_fusion": "fusion_prediction",
    "probability_likely_fusion": "fusion_probability"
})

print(f"Aligned test records: {len(df)}")
print(f"Publishers: {df['publisher'].nunique()}")

# ---------------------------------------------------------
# PUBLISHER GROUPS
# ---------------------------------------------------------

groups = {
    name: group.reset_index(drop=True)
    for name, group in df.groupby("publisher")
}

def macro_f1(group, prediction_column):
    return f1_score(
        group["label"],
        group[prediction_column],
        labels=[0, 1],
        average="macro",
        zero_division=0
    )

# ---------------------------------------------------------
# PUBLISHER-WISE DELTA
# ---------------------------------------------------------

publisher_rows = []

for publisher, group in groups.items():

    image_f1 = macro_f1(group, "image_prediction")
    fusion_f1 = macro_f1(group, "fusion_prediction")

    publisher_rows.append({
        "publisher": publisher,
        "samples": len(group),
        "image_macro_f1": image_f1,
        "fusion_macro_f1": fusion_f1,
        "fusion_minus_image": fusion_f1 - image_f1
    })

publisher_delta = pd.DataFrame(publisher_rows)

publisher_delta.to_csv(
    RESULT_DIR / "fusion_vs_image_publisher_delta.csv",
    index=False
)

print("\nPUBLISHER-WISE FUSION IMPROVEMENT")
print(
    publisher_delta.sort_values(
        "fusion_minus_image",
        ascending=False
    ).to_string(index=False)
)

# ---------------------------------------------------------
# BOOTSTRAP FUNCTIONS
# ---------------------------------------------------------

def calculate_pooled_metrics(sample):

    y = sample["label"].to_numpy()

    image_pred = sample["image_prediction"].to_numpy()
    fusion_pred = sample["fusion_prediction"].to_numpy()

    image_prob = sample["image_probability"].to_numpy()
    fusion_prob = sample["fusion_probability"].to_numpy()

    return {
        "macro_f1": (
            f1_score(y, fusion_pred, labels=[0, 1],
                     average="macro", zero_division=0)
            -
            f1_score(y, image_pred, labels=[0, 1],
                     average="macro", zero_division=0)
        ),
        "accuracy": (
            accuracy_score(y, fusion_pred)
            -
            accuracy_score(y, image_pred)
        ),
        "roc_auc": (
            roc_auc_score(y, fusion_prob)
            -
            roc_auc_score(y, image_prob)
        )
    }


def bootstrap_comparison(selected_groups, iterations, rng):

    publishers = list(selected_groups.keys())

    if len(publishers) < 2:
        raise ValueError("Not enough publishers for bootstrap.")

    differences = {
        "pooled_macro_f1": [],
        "pooled_accuracy": [],
        "pooled_roc_auc": [],
        "mean_publisher_macro_f1": []
    }

    for _ in range(iterations):

        sampled_publishers = rng.choice(
            publishers,
            size=len(publishers),
            replace=True
        )

        sampled_frames = [
            selected_groups[p]
            for p in sampled_publishers
        ]

        sample = pd.concat(
            sampled_frames,
            ignore_index=True
        )

        pooled = calculate_pooled_metrics(sample)

        differences["pooled_macro_f1"].append(
            pooled["macro_f1"]
        )

        differences["pooled_accuracy"].append(
            pooled["accuracy"]
        )

        differences["pooled_roc_auc"].append(
            pooled["roc_auc"]
        )

        image_scores = [
            macro_f1(selected_groups[p], "image_prediction")
            for p in sampled_publishers
        ]

        fusion_scores = [
            macro_f1(selected_groups[p], "fusion_prediction")
            for p in sampled_publishers
        ]

        differences["mean_publisher_macro_f1"].append(
            np.mean(fusion_scores) - np.mean(image_scores)
        )

    results = {}

    for metric, values in differences.items():

        values = np.asarray(values)

        lower, upper = np.percentile(
            values,
            [2.5, 97.5]
        )

        probability_nonpositive = np.mean(values <= 0)
        probability_nonnegative = np.mean(values >= 0)

        approximate_p = min(
            1.0,
            2 * min(
                probability_nonpositive,
                probability_nonnegative
            )
        )

        results[metric] = {
            "mean_difference": float(np.mean(values)),
            "ci_95_lower": float(lower),
            "ci_95_upper": float(upper),
            "bootstrap_two_sided_p_approx": float(approximate_p)
        }

    return results


# ---------------------------------------------------------
# RUN BOOTSTRAP
# ---------------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

print("\nRunning publisher-cluster bootstrap...")
print(f"Iterations: {BOOTSTRAPS}")

results = {}

# All publishers
results["all_14_publishers"] = bootstrap_comparison(
    groups,
    BOOTSTRAPS,
    rng
)

# Exclude publishers with fewer than 30 records
groups_30 = {
    name: group
    for name, group in groups.items()
    if len(group) >= 30
}

results["publishers_with_at_least_30_records"] = (
    bootstrap_comparison(
        groups_30,
        BOOTSTRAPS,
        rng
    )
)

# Exclude publishers with fewer than 100 records
groups_100 = {
    name: group
    for name, group in groups.items()
    if len(group) >= 100
}

results["publishers_with_at_least_100_records"] = (
    bootstrap_comparison(
        groups_100,
        BOOTSTRAPS,
        rng
    )
)

# ---------------------------------------------------------
# DISPLAY AND SAVE
# ---------------------------------------------------------

for subset, metrics in results.items():

    print("\n" + "=" * 70)
    print(subset.upper())
    print("=" * 70)

    for metric, values in metrics.items():

        print(f"\n{metric}")

        print(
            f"Difference: {values['mean_difference']:.5f}"
        )

        print(
            "95% CI: "
            f"[{values['ci_95_lower']:.5f}, "
            f"{values['ci_95_upper']:.5f}]"
        )

        print(
            "Approx. bootstrap p-value: "
            f"{values['bootstrap_two_sided_p_approx']:.5f}"
        )

output_path = RESULT_DIR / "fusion_bootstrap_results.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nSaved:", output_path)