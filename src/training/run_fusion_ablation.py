
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN


ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = ROOT / "datasets/processed/fusion/fusion_index.csv"
TEXT_PATH = ROOT / "datasets/processed/fusion/text_embeddings/distilbert_title_embeddings.npy"

CHECKPOINT_DIR = ROOT / "checkpoints/upfd_root_gcn"
OUTPUT_DIR = ROOT / "checkpoints/fusion_ablation"
RESULT_DIR = ROOT / "results/fusion_ablation"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 100
BATCH_SIZE = 32
PATIENCE = 15
SEED = 42

CONFIGS = {
    "gossipcop": ("spacy", "gossipcop_spacy_best.pt"),
    "politifact": ("bert", "politifact_bert_best.pt")
}


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class AblationClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.network(x)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist()
    }


@torch.inference_mode()
def get_graph_embeddings(dataset, feature, checkpoint_file, df):
    loader = UPFDLoader(dataset=dataset, feature=feature)

    model = UPFDRootGCN(
        input_dim=loader.x.shape[1],
        hidden_dim=128,
        num_classes=2,
        dropout=0.5
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_file,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    embeddings = {}

    for graph_id in sorted(df["graph_id"].unique()):
        graph = loader.get_graph(int(graph_id))
        x, adjacency, _ = prepare_graph(graph, DEVICE)

        embeddings[int(graph_id)] = (
            model.encode(x, adjacency).cpu().numpy()
        )

    return embeddings


def make_loader(df, modality, text, graph, shuffle):
    if modality == "text":
        x = text[df["embedding_index"].to_numpy(dtype=int)]

    else:
        x = np.asarray([
            graph[int(gid)] for gid in df["graph_id"]
        ])

    y = df["label_id"].to_numpy(dtype=int)

    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    actual, predicted = [], []

    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            total_loss += criterion(logits, y).item()

            actual.extend(y.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())

    result = metrics(actual, predicted)
    result["loss"] = total_loss / max(len(loader), 1)
    return result


def run_experiment(dataset_name, modality, df, text, graph):
    subset = df[
        df["dataset"].str.lower() == dataset_name
    ].copy()

    train_df = subset[subset["split"] == "train"]
    val_df = subset[subset["split"] == "validation"]
    test_df = subset[subset["split"] == "test"]

    train_loader = make_loader(
        train_df, modality, text, graph, True
    )
    val_loader = make_loader(
        val_df, modality, text, graph, False
    )
    test_loader = make_loader(
        test_df, modality, text, graph, False
    )

    input_dim = train_loader.dataset.tensors[0].shape[1]
    model = AblationClassifier(input_dim).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.01
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1
    best_epoch = 0
    patience = 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (
        OUTPUT_DIR / f"{dataset_name}_{modality}_best.pt"
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        val_result = evaluate(model, val_loader, criterion)

        print(
            f"{dataset_name} | {modality} | "
            f"Epoch {epoch:03d} | "
            f"Train Loss {train_loss / len(train_loader):.4f} | "
            f"Val F1 {val_result['macro_f1']:.4f}"
        )

        if val_result["macro_f1"] > best_f1:
            best_f1 = val_result["macro_f1"]
            best_epoch = epoch
            patience = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_macro_f1": best_f1
            }, checkpoint_path)
        else:
            patience += 1

        if patience >= PATIENCE:
            break

    best = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )
    model.load_state_dict(best["model_state_dict"])

    test_result = evaluate(model, test_loader, criterion)

    print(
        f"\n{dataset_name} {modality} TEST: "
        f"Accuracy={test_result['accuracy']:.4f}, "
        f"Macro-F1={test_result['macro_f1']:.4f}\n"
    )

    return {
        "dataset": dataset_name,
        "modality": modality,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "test": test_result
    }


def main():
    seed_everything()

    print("Device:", DEVICE)

    df = pd.read_csv(INDEX_PATH)
    text = np.load(TEXT_PATH)

    # Keep the original row positions used by the embedding file.
    df["embedding_index"] = np.arange(len(df))

    all_results = []

    for dataset_name, (feature, checkpoint_name) in CONFIGS.items():
        print("\n" + "=" * 60)
        print("DATASET:", dataset_name.upper())
        print("=" * 60)

        subset = df[
            df["dataset"].str.lower() == dataset_name
        ].copy()

        graph = get_graph_embeddings(
            dataset_name,
            feature,
            CHECKPOINT_DIR / checkpoint_name,
            subset
        )

        for modality in ["text", "graph"]:
            result = run_experiment(
                dataset_name,
                modality,
                df,
                text,
                graph
            )
            all_results.append(result)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        RESULT_DIR / "ablation_results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(all_results, f, indent=4)

    print("\nALL ABLATION EXPERIMENTS COMPLETED.")
    print("Results:", RESULT_DIR / "ablation_results.json")


if __name__ == "__main__":
    main()
