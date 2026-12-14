
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]
UPFD_DIR = ROOT / "datasets" / "raw" / "upfd"

FEATURES = {
    "bert": "new_bert_feature.npz",
    "content": "new_content_feature.npz",
    "profile": "new_profile_feature.npz",
    "spacy": "new_spacy_feature.npz",
}


class UPFDLoader:

    def __init__(self, dataset="gossipcop", feature="profile"):

        dataset = dataset.lower().strip()
        feature = feature.lower().strip()

        if dataset not in ("gossipcop", "politifact"):
            raise ValueError(f"Unknown UPFD dataset: {dataset}")

        if feature not in FEATURES:
            raise ValueError(f"Unknown feature type: {feature}")

        self.dataset = dataset
        self.feature = feature
        self.folder = UPFD_DIR / dataset

        self.labels = np.load(self.folder / "graph_labels.npy")

        self.node_graph_id = np.load(
            self.folder / "node_graph_id.npy"
        )

        self.edges = np.loadtxt(
            self.folder / "A.txt",
            delimiter=",",
            dtype=np.int64
        ).reshape(-1, 2)

        self.splits = {
            "train": np.load(self.folder / "train_idx.npy"),
            "validation": np.load(self.folder / "val_idx.npy"),
            "test": np.load(self.folder / "test_idx.npy"),
        }

        self.x = load_npz(
            self.folder / FEATURES[feature]
        ).tocsr()

        self.num_graphs = len(self.labels)

        self._validate()
        self._cache_graph_structure()

    def _validate(self):

        if self.x.shape[0] != len(self.node_graph_id):
            raise ValueError("Feature and node counts do not match.")

        if self.edges.size and (
            self.edges.min() < 0
            or self.edges.max() >= len(self.node_graph_id)
        ):
            raise ValueError("Invalid edge endpoint.")

        for split_name, indices in self.splits.items():

            if np.any(indices < 0) or np.any(indices >= self.num_graphs):
                raise ValueError(
                    f"Invalid graph index in {split_name}."
                )

    def _cache_graph_structure(self):

        # Cache nodes belonging to each graph.
        self.graph_nodes = [
            np.flatnonzero(self.node_graph_id == graph_id)
            for graph_id in range(self.num_graphs)
        ]

        # Keep only edges whose endpoints belong to the same graph.
        edge_graph_ids = self.node_graph_id[self.edges[:, 0]]

        same_graph = (
            edge_graph_ids == self.node_graph_id[self.edges[:, 1]]
        )

        valid_edges = self.edges[same_graph]
        edge_graph_ids = edge_graph_ids[same_graph]

        order = np.argsort(edge_graph_ids, kind="stable")

        valid_edges = valid_edges[order]
        edge_graph_ids = edge_graph_ids[order]

        counts = np.bincount(
            edge_graph_ids,
            minlength=self.num_graphs
        )

        offsets = np.concatenate(([0], np.cumsum(counts)))

        self.graph_edges = [
            valid_edges[offsets[i]:offsets[i + 1]]
            for i in range(self.num_graphs)
        ]

    def get_graph(self, graph_id):

        graph_id = int(graph_id)

        if not 0 <= graph_id < self.num_graphs:
            raise IndexError("Invalid graph ID.")

        node_indices = self.graph_nodes[graph_id]
        graph_edges = self.graph_edges[graph_id]

        # Convert global node IDs into local graph IDs.
        local_edges = np.searchsorted(
            node_indices,
            graph_edges
        ).T

        graph_features = self.x[node_indices]

        return {
            "graph_id": graph_id,
            "x": graph_features,
            "edge_index": local_edges,
            "y": self.labels[graph_id],
            "num_nodes": len(node_indices),
            "num_edges": len(graph_edges),
        }

    def get_split(self, split):

        if split not in self.splits:
            raise ValueError(f"Unknown split: {split}")

        return self.splits[split]


if __name__ == "__main__":

    for dataset in ["gossipcop", "politifact"]:

        loader = UPFDLoader(
            dataset=dataset,
            feature="profile"
        )

        print("\n" + "=" * 50)
        print("Dataset:", dataset.upper())
        print("Feature matrix:", loader.x.shape)
        print("Graphs:", loader.num_graphs)

        for split in ["train", "validation", "test"]:
            print(split + ":", len(loader.get_split(split)))

        sample_id = int(loader.get_split("train")[0])
        graph = loader.get_graph(sample_id)

        print("\nSample graph:")
        print("Graph ID:", graph["graph_id"])
        print("Nodes:", graph["num_nodes"])
        print("Edges:", graph["num_edges"])
        print("Feature shape:", graph["x"].shape)
        print("Edge index shape:", graph["edge_index"].shape)
        print("Raw label:", graph["y"])
