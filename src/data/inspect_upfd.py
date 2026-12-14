
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UPFD_DIR = ROOT / "datasets" / "raw" / "upfd"

for dataset in ["gossipcop", "politifact"]:
    folder = UPFD_DIR / dataset

    print("\n" + "=" * 55)
    print("DATASET:", dataset.upper())
    print("=" * 55)

    for filename in [
        "new_bert_feature.npz",
        "new_content_feature.npz",
        "new_profile_feature.npz",
        "new_spacy_feature.npz"
    ]:
        path = folder / filename

        if not path.exists():
            print(f"\nMissing: {filename}")
            continue

        data = np.load(path)

        print(f"\n{filename}")
        print("Keys:", data.files)

        for key in data.files:
            arr = data[key]
            print(
                f"  {key}: shape={arr.shape}, "
                f"dtype={arr.dtype}"
            )

    graph_labels = np.load(folder / "graph_labels.npy")
    print("\nGraph labels:", graph_labels.shape)
    print("Label distribution:", np.unique(
        graph_labels, return_counts=True
    ))

    node_graph_id = np.load(folder / "node_graph_id.npy")
    print("Node graph IDs:", node_graph_id.shape)
    print("Unique graphs:", len(np.unique(node_graph_id)))

    with open(folder / "A.txt", "r") as f:
        print("First 5 edges:")
        for _ in range(5):
            print(f.readline().strip())
