
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]
UPFD_DIR = ROOT / "datasets" / "raw" / "upfd"

FEATURES = [
    "new_bert_feature.npz",
    "new_content_feature.npz",
    "new_profile_feature.npz",
    "new_spacy_feature.npz"
]

for dataset in ["gossipcop", "politifact"]:
    folder = UPFD_DIR / dataset

    print("\n" + "=" * 60)
    print("DATASET:", dataset.upper())
    print("=" * 60)

    graph_labels = np.load(folder / "graph_labels.npy")
    node_graph_id = np.load(folder / "node_graph_id.npy")

    print("Graphs:", len(graph_labels))
    print("Nodes:", len(node_graph_id))
    print("Graph ID range:", node_graph_id.min(), node_graph_id.max())

    # Inspect feature matrices
    for filename in FEATURES:
        path = folder / filename
        matrix = load_npz(path)

        print(
            f"{filename}: shape={matrix.shape}, "
            f"nonzero={matrix.nnz}, "
            f"dtype={matrix.dtype}"
        )

    # Inspect edge list
    edges = np.loadtxt(folder / "A.txt", delimiter=",", dtype=np.int64)

    print("\nEdges shape:", edges.shape)
    print("Minimum node index:", edges.min())
    print("Maximum node index:", edges.max())
    print("Invalid edge endpoints:", np.sum(edges >= len(node_graph_id)))

    # Inspect official splits
    for split in ["train", "val", "test"]:
        path = folder / f"{split}_idx.npy"

        if path.exists():
            indices = np.load(path)
            print(
                f"{split}: count={len(indices)}, "
                f"min={indices.min()}, max={indices.max()}, "
                f"unique={len(np.unique(indices))}"
            )
        else:
            print(f"{split}: FILE NOT FOUND")

    # Check graph-level split coverage
    split_arrays = []
    for split in ["train", "val", "test"]:
        path = folder / f"{split}_idx.npy"
        if path.exists():
            split_arrays.append(np.load(path))

    if len(split_arrays) == 3:
        combined = np.concatenate(split_arrays)
        print("\nTotal split indices:", len(combined))
        print("Unique split indices:", len(np.unique(combined)))
        print("Missing graph indices:", len(graph_labels) - len(np.unique(combined)))
