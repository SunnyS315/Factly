
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT / "results" / "vldbench" / "within_publisher"
)

OUTPUT_DIR = INPUT_DIR / "bootstrap_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 3000
SEED = 42

MODEL_FILES = {
    "text": "text_only_predictions.csv",
    "image": "image_only_predictions.csv",
    "fusion": "fusion_predictions.csv",
}


# --------------------------------------------------
# LOAD AND ALIGN PREDICTIONS
# --------------------------------------------------

print("Loading predictions...")

frames = {}

for name, filename in MODEL_FILES.items():

    path = INPUT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    required = {
        "unique_id",
        "publisher_group",
        "label",
        "probability_likely",
    }

    if not required.issubset(frame.columns):
        raise ValueError(
            f"{filename} missing columns: "
            f"{required - set(frame.columns)}"
        )

    if frame["unique_id"].duplicated().any():
        raise ValueError(
            f"Duplicate unique_id in {filename}"
        )

    frames[name] = frame[
        [
            "unique_id",
            "publisher_group",
            "label",
            "probability_likely",
        ]
    ].rename(
        columns={
            "probability_likely": f"{name}_prob"
        }
    )


data = frames["image"].rename(
    columns={"label": "label_image"}
)

for name in ["text", "fusion"]:

    data = data.merge(
        frames[name].rename(
            columns={"label": f"label_{name}"}
        ),
        on=["unique_id", "publisher_group"],
        how="inner",
        validate="one_to_one"
    )

if not (
    (data["label_image"] == data["label_text"]).all()
    and (data["label_image"] == data["label_fusion"]).all()
):
    raise ValueError("Model labels do not match.")

data["label"] = data["label_image"]

print("Aligned test records:", len(data))
print("Publishers:", data["publisher_group"].nunique())


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(frame, probability_column):

    y_true = frame["label"].to_numpy()
    probabilities = frame[probability_column].to_numpy()

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, predictions)

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    try:
        auc = roc_auc_score(y_true, probabilities)
    except ValueError:
        auc = np.nan

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "roc_auc": auc,
    }


# --------------------------------------------------
# OVERALL RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("OVERALL MODEL RESULTS")
print("=" * 65)

overall = []

for model in ["text", "image", "fusion"]:

    metrics = calculate_metrics(data, f"{model}_prob")

    overall.append({
        "model": model,
        **metrics
    })

overall_df = pd.DataFrame(overall)

print(overall_df.round(4).to_string(index=False))

overall_df.to_csv(
    OUTPUT_DIR / "overall_metrics.csv",
    index=False
)


# --------------------------------------------------
# PUBLISHER-WISE RESULTS
# --------------------------------------------------

print("\nCalculating publisher-wise metrics...")

publisher_results = []

for publisher, group in data.groupby("publisher_group"):

    row = {
        "publisher": publisher,
        "records": len(group),
    }

    for model in ["image", "fusion"]:

        metrics = calculate_metrics(
            group, f"{model}_prob"
        )

        for metric, value in metrics.items():
            row[f"{model}_{metric}"] = value

    row["fusion_minus_image_macro_f1"] = (
        row["fusion_macro_f1"] -
        row["image_macro_f1"]
    )

    row["fusion_minus_image_accuracy"] = (
        row["fusion_accuracy"] -
        row["image_accuracy"]
    )

    publisher_results.append(row)


publisher_df = pd.DataFrame(publisher_results)

publisher_df = publisher_df.sort_values(
    "fusion_minus_image_macro_f1",
    ascending=False
)

print(
    publisher_df[
        [
            "publisher",
            "records",
            "image_macro_f1",
            "fusion_macro_f1",
            "fusion_minus_image_macro_f1",
        ]
    ].round(4).to_string(index=False)
)

publisher_df.to_csv(
    OUTPUT_DIR / "publisher_wise_metrics.csv",
    index=False
)


# --------------------------------------------------
# PAIRED PUBLISHER-CLUSTER BOOTSTRAP
# --------------------------------------------------

print("\n" + "=" * 65)
print("PUBLISHER-CLUSTER BOOTSTRAP")
print("=" * 65)

rng = np.random.default_rng(SEED)

publishers = data["publisher_group"].unique()

publisher_frames = {
    publisher: data[
        data["publisher_group"] == publisher
    ].reset_index(drop=True)
    for publisher in publishers
}

differences = {
    "accuracy": [],
    "macro_f1": [],
    "roc_auc": [],
}

for iteration in range(N_BOOTSTRAPS):

    sampled_publishers = rng.choice(
        publishers,
        size=len(publishers),
        replace=True
    )

    sampled_parts = []

    for publisher in sampled_publishers:
        sampled_parts.append(
            publisher_frames[publisher]
        )

    sample = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    image_metrics = calculate_metrics(
        sample, "image_prob"
    )

    fusion_metrics = calculate_metrics(
        sample, "fusion_prob"
    )

    for metric in differences:

        image_value = image_metrics[metric]
        fusion_value = fusion_metrics[metric]

        if np.isfinite(image_value) and np.isfinite(fusion_value):
            differences[metric].append(
                fusion_value - image_value
            )

    if (iteration + 1) % 500 == 0:
        print(
            f"Completed {iteration + 1}/{N_BOOTSTRAPS}"
        )


# --------------------------------------------------
# CONFIDENCE INTERVALS
# --------------------------------------------------

summary = []

for metric, values in differences.items():

    values = np.asarray(values)

    lower, upper = np.percentile(
        values, [2.5, 97.5]
    )

    summary.append({
        "metric": metric,
        "mean_difference": np.mean(values),
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_replicates": len(values),
        "fraction_positive": np.mean(values > 0),
    })


summary_df = pd.DataFrame(summary)

print("\nFusion minus image-only:")
print(summary_df.round(5).to_string(index=False))

summary_df.to_csv(
    OUTPUT_DIR / "paired_cluster_bootstrap.csv",
    index=False
)

print("\nSaved results to:")
print(OUTPUT_DIR)
