
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.fusion_predictor import FusionPredictor

index = pd.read_csv(
    PROJECT_ROOT / "datasets/processed/fusion/fusion_index.csv"
)

predictor = FusionPredictor()

for dataset in ["gossipcop", "politifact"]:

    records = index[
        (index["dataset"] == dataset)
        & (~index["csv_label_conflict"].astype(bool))
    ]

    record = records.iloc[0]
    graph_id = int(record["graph_id"])

    print("\n" + "=" * 60)
    print("Dataset:", dataset)
    print("Graph ID:", graph_id)

    result = predictor.predict(dataset, graph_id)

    for key, value in result.items():
        print(f"{key}: {value}")
