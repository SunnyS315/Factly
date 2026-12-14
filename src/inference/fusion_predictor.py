
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN
from src.models.text_graph_fusion import TextGraphFusion


ROOT = Path(__file__).resolve().parents[2]
FUSION_INDEX = ROOT / "datasets/processed/fusion/fusion_index.csv"

TEXT_MODEL_NAME = "distilbert-base-uncased"

CONFIGS = {
    "gossipcop": {
        "feature": "spacy",
        "gcn_checkpoint": ROOT / "checkpoints/upfd_root_gcn/gossipcop_spacy_best.pt",
        "fusion_checkpoint": ROOT / "checkpoints/text_graph_fusion/gossipcop_fusion_best.pt",
        "input_dim": 300,
    },
    "politifact": {
        "feature": "bert",
        "gcn_checkpoint": ROOT / "checkpoints/upfd_root_gcn/politifact_bert_best.pt",
        "fusion_checkpoint": ROOT / "checkpoints/text_graph_fusion/politifact_fusion_best.pt",
        "input_dim": 768,
    },
}

LABELS = {
    0: "Real",
    1: "Fake",
}


class FusionPredictor:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if not FUSION_INDEX.exists():
            raise FileNotFoundError(FUSION_INDEX)

        self.index = pd.read_csv(FUSION_INDEX)
        self.loaders = {}
        self.gcn_models = {}
        self.fusion_models = {}

        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
        self.text_encoder = AutoModel.from_pretrained(TEXT_MODEL_NAME)
        self.text_encoder.to(self.device)
        self.text_encoder.eval()

    def _load_models(self, dataset):
        dataset = dataset.lower().strip()

        if dataset not in CONFIGS:
            raise ValueError("Dataset must be 'gossipcop' or 'politifact'.")

        if dataset in self.fusion_models:
            return

        config = CONFIGS[dataset]

        for path in (
            config["gcn_checkpoint"],
            config["fusion_checkpoint"],
        ):
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {path}")

        gcn_checkpoint = torch.load(
            config["gcn_checkpoint"],
            map_location=self.device,
            weights_only=False,
        )

        gcn_model = UPFDRootGCN(
            input_dim=config["input_dim"],
            hidden_dim=128,
            num_classes=2,
            dropout=0.5,
        )

        gcn_model.load_state_dict(
            gcn_checkpoint["model_state_dict"],
            strict=True,
        )
        gcn_model.to(self.device)
        gcn_model.eval()

        fusion_checkpoint = torch.load(
            config["fusion_checkpoint"],
            map_location=self.device,
            weights_only=False,
        )

        graph_dim = fusion_checkpoint["graph_dim"]

        fusion_model = TextGraphFusion(
            text_dim=768,
            graph_dim=graph_dim,
            fusion_dim=256,
            num_classes=2,
            dropout=0.3,
        )

        fusion_model.load_state_dict(
            fusion_checkpoint["model_state_dict"],
            strict=True,
        )
        fusion_model.to(self.device)
        fusion_model.eval()

        self.gcn_models[dataset] = gcn_model
        self.fusion_models[dataset] = fusion_model

    def _load_dataset(self, dataset):
        if dataset not in self.loaders:
            self.loaders[dataset] = UPFDLoader(
                dataset=dataset,
                feature=CONFIGS[dataset]["feature"],
            )

        return self.loaders[dataset]

    def _get_record(self, dataset, graph_id):
        rows = self.index[
            (self.index["dataset"] == dataset)
            & (self.index["graph_id"] == int(graph_id))
        ]

        if len(rows) == 0:
            raise ValueError(
                f"No fusion-index record for {dataset}, graph_id={graph_id}"
            )

        if len(rows) > 1:
            raise ValueError(
                f"Multiple fusion-index records found for {dataset}, "
                f"graph_id={graph_id}"
            )

        record = rows.iloc[0]

        if bool(record["csv_label_conflict"]):
            raise ValueError(
                f"Label conflict for {dataset}, graph_id={graph_id}. "
                "This record is excluded from fusion inference."
            )

        title = str(record["title"]).strip()

        if not title or title.lower() == "nan":
            raise ValueError("The indexed news title is empty.")

        return record, title

    @torch.inference_mode()
    def _encode_title(self, title):
        tokens = self.tokenizer(
            title,
            max_length=128,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        tokens = {
            key: value.to(self.device)
            for key, value in tokens.items()
        }

        outputs = self.text_encoder(**tokens)
        hidden = outputs.last_hidden_state

        mask = tokens["attention_mask"].unsqueeze(-1).float()

        embedding = (hidden * mask).sum(dim=1)
        embedding = embedding / mask.sum(dim=1).clamp(min=1e-9)

        return embedding.squeeze(0)

    @torch.inference_mode()
    def predict(self, dataset, graph_id):
        dataset = dataset.lower().strip()
        graph_id = int(graph_id)

        self._load_models(dataset)

        record, title = self._get_record(dataset, graph_id)
        loader = self._load_dataset(dataset)

        graph = loader.get_graph(graph_id)
        x, adjacency, _ = prepare_graph(graph, self.device)

        graph_embedding = self.gcn_models[dataset].encode(
            x, adjacency
        )

        text_embedding = self._encode_title(title)

        logits = self.fusion_models[dataset](
            text_embedding.unsqueeze(0),
            graph_embedding.unsqueeze(0),
        )

        probabilities = torch.softmax(logits, dim=1).squeeze(0)

        class_id = int(torch.argmax(probabilities).item())

        return {
            "model": "FACTLY Text-Graph Fusion",
            "dataset": dataset,
            "graph_id": graph_id,
            "title": title,
            "prediction": LABELS[class_id],
            "class_id": class_id,
            "confidence": float(probabilities[class_id].item()),
            "probabilities": {
                LABELS[i]: float(probabilities[i].item())
                for i in range(2)
            },
            "reference_label": str(record["label"]),
            "split": str(record["split"]),
            "graph_info": {
                "nodes": graph["num_nodes"],
                "edges": graph["num_edges"],
                "feature_type": CONFIGS[dataset]["feature"],
            },
        }
