from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results" / "vldbench" / "baselines"

MODELS = [
    "text_only",
    "image_only",
    "text_image_fusion"
]

results = []

for model_name in MODELS:

    path = RESULT_DIR / f"{model_name}_test_predictions.csv"
    df = pd.read_csv(path)

    for publisher, group in df.groupby("publisher_group"):

        y_true = group["label"]
        y_pred = group["predicted_label"]
        y_prob = group["probability_likely"]

        results.append({
            "model": model_name,
            "publisher": publisher,
            "samples": len(group),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),
            "roc_auc": (
                roc_auc_score(y_true, y_prob)
                if y_true.nunique() == 2
                else np.nan
            )
        })

publisher_results = pd.DataFrame(results)

output_path = RESULT_DIR / "publisher_wise_results.csv"

publisher_results.to_csv(output_path, index=False)

print("\nPUBLISHER-WISE RESULTS")
print("=" * 90)

for model in MODELS:

    print(f"\n{model.upper()}")

    subset = publisher_results[
        publisher_results["model"] == model
    ].sort_values("macro_f1", ascending=False)

    print(
        subset.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

print("\nAVERAGE PERFORMANCE ACROSS PUBLISHERS")
print("=" * 90)

summary = publisher_results.groupby("model").agg(
    mean_publisher_f1=("macro_f1", "mean"),
    median_publisher_f1=("macro_f1", "median"),
    mean_publisher_accuracy=("accuracy", "mean"),
    publisher_count=("publisher", "nunique")
)

print(summary.to_string())

print(f"\nSaved: {output_path}")