
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.factly_predictor import FactlyPredictor


def main():
    factly = FactlyPredictor()

    print("\n========== FACTLY 2.0 ==========")

    # Test 1: Text inference
    print("\n[1] TEXT INFERENCE")

    text_result = factly.predict(
        mode="text",
        model_name="distilbert",
        text=(
            "The government has announced a new policy "
            "to improve education across the country."
        ),
    )

    print(text_result)

    # Test 2: Graph inference
    print("\n[2] GRAPH INFERENCE")

    graph_result = factly.predict(
        mode="graph",
        dataset="gossipcop",
        graph_id=0,
    )

    print(graph_result)

    # Test 3: Fusion inference
    print("\n[3] TEXT-GRAPH FUSION")

    fusion_result = factly.predict(
        mode="fusion",
        dataset="gossipcop",
        graph_id=0,
    )

    print(fusion_result)


if __name__ == "__main__":
    main()
