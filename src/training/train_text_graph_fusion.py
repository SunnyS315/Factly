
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
    confusion_matrix,
    classification_report
)

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN
from src.models.text_graph_fusion import TextGraphFusion


ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = ROOT / "datasets/processed/fusion/fusion_index.csv"
TEXT_EMBEDDINGS_PATH = (
    ROOT / "datasets/processed/fusion/text_embeddings/"
    "distilbert_title_embeddings.npy"
)

CHECKPOINT_DIR = ROOT / "checkpoints/upfd_root_gcn"
OUTPUT_DIR = ROOT / "checkpoints/text_graph_fusion"
RESULT_DIR = ROOT / "results/text_graph_fusion"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 15
SEED = 42

CONFIGS = {
    "gossipcop": {
        "feature": "spacy",
        "checkpoint": "gossipcop_spacy_best.pt"
    },
    "politifact": {
        "feature": "bert",
        "checkpoint": "politifact_bert_best.pt"
    }
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }


def load_root_gcn(dataset, feature, checkpoint_path, input_dim):
    model = UPFDRootGCN(
        input_dim=input_dim,
        hidden_dim=128,
        num_classes=2,
        dropout=0.5
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print(
        f"{dataset}: loaded Root GCN "
        f"(feature={feature}, input_dim={input_dim})"
    )

    return model


@torch.inference_mode()
def extract_graph_embeddings(loader, graph_model, dataframe):
    embeddings = {}

    for row in dataframe.itertuples(index=False):
        graph_id = int(row.graph_id)

        graph = loader.get_graph(graph_id)
        x, adjacency, _ = prepare_graph(graph, DEVICE)

        graph_embedding = graph_model.encode(x, adjacency)

        embeddings[graph_id] = (
            graph_embedding.float().cpu().numpy()
        )

    return embeddings


def make_dataset(df, text_embeddings, graph_embeddings):
    text_list = []
    graph_list = []
    labels = []

    for row in df.itertuples(index=False):
        row_index = row.Index
        graph_id = int(row.graph_id)

        text_list.append(text_embeddings[row_index])
        graph_list.append(graph_embeddings[graph_id])
        labels.append(int(row.label_id))

    return TensorDataset(
        torch.tensor(np.asarray(text_list), dtype=torch.float32),
        torch.tensor(np.asarray(graph_list), dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long)
    )


def evaluate(model, loader, criterion=None):
    model.eval()

    all_labels = []
    all_predictions = []
    total_loss = 0.0

    with torch.inference_mode():
        for text, graph, labels in loader:
            text = text.to(DEVICE)
            graph = graph.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(text, graph)

            if criterion is not None:
                total_loss += criterion(logits, labels).item()

            predictions = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    metrics = calculate_metrics(all_labels, all_predictions)

    if criterion is not None:
        metrics["loss"] = total_loss / max(len(loader), 1)

    return metrics, all_labels, all_predictions


def train_dataset(dataset_name, text_embeddings, full_df):
    print("\n" + "=" * 65)
    print("TRAINING:", dataset_name.upper())
    print("=" * 65)

    config = CONFIGS[dataset_name]

    df = full_df[
        full_df["dataset"].str.lower() == dataset_name
    ].copy()

    df = df.reset_index().rename(columns={"index": "original_index"})

    # Keep the original embedding row indices.
    df["embedding_index"] = df["original_index"]

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(
        f"Train: {len(train_df)} | "
        f"Validation: {len(val_df)} | "
        f"Test: {len(test_df)}"
    )

    loader = UPFDLoader(
        dataset=dataset_name,
        feature=config["feature"]
    )

    input_dim = loader.x.shape[1]

    checkpoint_path = CHECKPOINT_DIR / config["checkpoint"]

    graph_model = load_root_gcn(
        dataset_name,
        config["feature"],
        checkpoint_path,
        input_dim
    )

    print("Extracting graph embeddings...")

    graph_embeddings = extract_graph_embeddings(
        loader,
        graph_model,
        df
    )

    print("Graph embeddings extracted:", len(graph_embeddings))

    # Construct datasets using the original fusion-index row.
    def create_tensor_dataset(part):
        text = text_embeddings[
            part["embedding_index"].to_numpy(dtype=int)
        ]

        graph = np.asarray([
            graph_embeddings[int(gid)]
            for gid in part["graph_id"]
        ])

        labels = part["label_id"].to_numpy(dtype=int)

        return TensorDataset(
            torch.tensor(text, dtype=torch.float32),
            torch.tensor(graph, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long)
        )

    train_data = create_tensor_dataset(train_df)
    val_data = create_tensor_dataset(val_df)
    test_data = create_tensor_dataset(test_df)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    graph_dim = train_data.tensors[1].shape[1]

    model = TextGraphFusion(
        text_dim=768,
        graph_dim=graph_dim,
        fusion_dim=256,
        num_classes=2,
        dropout=0.3
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_output = (
        OUTPUT_DIR / f"{dataset_name}_fusion_best.pt"
    )

    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for text, graph, labels in train_loader:
            text = text.to(DEVICE)
            graph = graph.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(text, graph)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)

        val_metrics, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": val_metrics
        })

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val F1: {val_metrics['macro_f1']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_val_macro_f1": best_val_f1,
                "dataset": dataset_name,
                "graph_feature": config["feature"],
                "graph_dim": graph_dim,
                "text_dim": 768
            }, checkpoint_output)

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    # Load the best validation checkpoint before test evaluation.
    best_checkpoint = torch.load(
        checkpoint_output,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_metrics, y_true, y_pred = evaluate(
        model,
        test_loader
    )

    print("\nBEST EPOCH:", best_epoch)
    print("BEST VALIDATION MACRO-F1:", round(best_val_f1, 4))

    print("\nTEST METRICS")
    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_true, y_pred))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            zero_division=0
        )
    )

    result = {
        "dataset": dataset_name,
        "graph_feature": config["feature"],
        "graph_dimension": graph_dim,
        "train_records": len(train_df),
        "validation_records": len(val_df),
        "test_records": len(test_df),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            output_dict=True,
            zero_division=0
        ),
        "history": history
    }

    with open(
        RESULT_DIR / f"{dataset_name}_fusion_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=4)

    print("\nSaved checkpoint:", checkpoint_output)
    print(
        "Saved results:",
        RESULT_DIR / f"{dataset_name}_fusion_metrics.json"
    )


def main():
    set_seed(SEED)

    print("Device:", DEVICE)

    full_df = pd.read_csv(INDEX_PATH)
    text_embeddings = np.load(TEXT_EMBEDDINGS_PATH)

    if len(full_df) != len(text_embeddings):
        raise ValueError(
            "Fusion index and text embedding counts do not match."
        )

    if text_embeddings.shape[1] != 768:
        raise ValueError("Expected 768-dimensional text embeddings.")

    # Run both datasets independently.
    for dataset_name in ["gossipcop", "politifact"]:
        train_dataset(
            dataset_name,
            text_embeddings,
            full_df
        )


if __name__ == "__main__":
    main()
