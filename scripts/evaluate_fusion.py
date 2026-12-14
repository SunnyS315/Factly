
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.fusion_predictor import FusionPredictor

index = pd.read_csv(
    PROJECT_ROOT / "datasets/processed/fusion/fusion_index.csv"
)

predictor = FusionPredictor()

output_dir = PROJECT_ROOT / "results/fusion_inference"
output_dir.mkdir(parents=True, exist_ok=True)

all_results = []

for dataset in ["gossipcop", "politifact"]:

    test_records = index[
        (index["dataset"] == dataset)
        & (index["split"] == "test")
        & (~index["csv_label_conflict"].astype(bool))
    ]

    y_true = []
    y_pred = []
    dataset_results = []

    print(f"\nEvaluating {dataset}: {len(test_records)} records")

    for _, record in tqdm(test_records.iterrows(), total=len(test_records)):
        graph_id = int(record["graph_id"])

        result = predictor.predict(dataset, graph_id)

        actual = 0 if str(record["label"]).lower() == "real" else 1
        predicted = result["class_id"]

        y_true.append(actual)
        y_pred.append(predicted)

        dataset_results.append({
            "dataset": dataset,
            "graph_id": graph_id,
            "title": result["title"],
            "actual": result["reference_label"],
            "predicted": result["prediction"],
            "confidence": result["confidence"],
            "correct": actual == predicted,
        })

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    print("\n", "=" * 55)
    print("DATASET:", dataset)
    print("Test samples:", len(y_true))
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro-F1:  {macro_f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0,
    ))

    all_results.extend(dataset_results)

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    output_dir / "fusion_test_predictions.csv",
    index=False,
)

print("\nSaved predictions to:", output_dir)
