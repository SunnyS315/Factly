import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from src.inference.text_predictor import TextPredictor

df = pd.read_csv("datasets/processed/isot/test.csv")
df = df.dropna(subset=["input_text", "label"])

sample = df

print("Validation samples:", len(sample))
print("Actual label distribution:", sample["label"].value_counts().to_dict())

for model_name in ["textcnn", "bilstm", "distilbert"]:
    print("\n" + "=" * 55)
    print("Evaluating:", model_name)

    predictor = TextPredictor(model_name)
    actual = []
    predicted = []

    for _, row in sample.iterrows():
        result = predictor.predict(str(row["input_text"]))
        actual.append(int(row["label"]))
        predicted.append(result["class_id"])

    print("Accuracy:", round(accuracy_score(actual, predicted), 4))
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["fake", "real"],
        zero_division=0
    ))

    del predictor

print("\nISOT sample validation completed.")
