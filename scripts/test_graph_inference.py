
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.graph_predictor import GraphPredictor


predictor = GraphPredictor()

tests = [
    ("gossipcop", 0),
    ("politifact", 0),
]

for dataset, graph_id in tests:
    print("\n", "=" * 50)
    print("Dataset:", dataset)
    print("Graph ID:", graph_id)

    result = predictor.predict(dataset, graph_id)

    for key, value in result.items():
        print(f"{key}: {value}")
