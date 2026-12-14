
from pathlib import Path

import torch

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN


ROOT = Path(__file__).resolve().parents[2]

GRAPH_CONFIGS = {
    "gossipcop": {
        "feature": "spacy",
        "checkpoint": ROOT / "checkpoints/upfd_root_gcn/gossipcop_spacy_best.pt",
        "input_dim": 300,
    },
    "politifact": {
        "feature": "bert",
        "checkpoint": ROOT / "checkpoints/upfd_root_gcn/politifact_bert_best.pt",
        "input_dim": 768,
    },
}

LABELS = {
    0: "Real",
    1: "Fake",
}


class GraphPredictor:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.models = {}
        self.loaders = {}

    def _load_model(self, dataset):
        dataset = dataset.lower().strip()

        if dataset not in GRAPH_CONFIGS:
            raise ValueError(
                "Dataset must be 'gossipcop' or 'politifact'."
            )

        if dataset not in self.models:
            config = GRAPH_CONFIGS[dataset]
            checkpoint_path = config["checkpoint"]

            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )

            model = UPFDRootGCN(
                input_dim=config["input_dim"],
                hidden_dim=128,
                num_classes=2,
                dropout=0.5,
            )

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True,
            )

            model.to(self.device)
            model.eval()

            self.models[dataset] = model

        return self.models[dataset]

    def _load_dataset(self, dataset):
        dataset = dataset.lower().strip()

        if dataset not in self.loaders:
            config = GRAPH_CONFIGS[dataset]

            self.loaders[dataset] = UPFDLoader(
                dataset=dataset,
                feature=config["feature"],
            )

        return self.loaders[dataset]

    @torch.inference_mode()
    def predict(self, dataset, graph_id):
        dataset = dataset.lower().strip()

        model = self._load_model(dataset)
        loader = self._load_dataset(dataset)

        graph = loader.get_graph(int(graph_id))

        x, adjacency, _ = prepare_graph(
            graph,
            self.device,
        )

        logits = model(x, adjacency)
        probabilities = torch.softmax(logits, dim=0)

        class_id = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[class_id].item())

        return {
            "model": "UPFD Root GCN",
            "dataset": dataset,
            "graph_id": int(graph_id),
            "prediction": LABELS[class_id],
            "class_id": class_id,
            "confidence": confidence,
            "probabilities": {
                LABELS[i]: float(probabilities[i].item())
                for i in range(2)
            },
            "graph_info": {
                "nodes": graph["num_nodes"],
                "edges": graph["num_edges"],
                "feature_type": GRAPH_CONFIGS[dataset]["feature"],
            },
        }
