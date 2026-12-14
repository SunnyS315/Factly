
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_gcn import UPFDGCN


ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, indices, device):
    model.eval()

    targets = []
    predictions = []

    with torch.no_grad():
        for graph_id in indices:
            graph = loader.get_graph(int(graph_id))

            x, adjacency, y = prepare_graph(graph, device)

            logits = model(x, adjacency)

            predictions.append(logits.argmax(dim=0).item())
            targets.append(y.item())

    accuracy = accuracy_score(targets, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }


def main(args):
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Dataset:", args.dataset)
    print("Feature:", args.feature)

    loader = UPFDLoader(
        dataset=args.dataset,
        feature=args.feature
    )

    train_indices = loader.get_split("train")
    val_indices = loader.get_split("validation")
    test_indices = loader.get_split("test")

    model = UPFDGCN(
        input_dim=loader.x.shape[1],
        hidden_dim=args.hidden_dim,
        num_classes=2,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    criterion = nn.CrossEntropyLoss()

    checkpoint_dir = (
        ROOT / "checkpoints" / "upfd_gcn"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        checkpoint_dir /
        f"{args.dataset}_{args.feature}_best.pt"
    )

    metrics_path = (
        checkpoint_dir /
        f"{args.dataset}_{args.feature}_metrics.json"
    )

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    print("\nStarting training...")
    print("Training graphs:", len(train_indices))
    print("Validation graphs:", len(val_indices))
    print("Test graphs:", len(test_indices))

    for epoch in range(1, args.epochs + 1):
        model.train()

        random_order = np.random.permutation(train_indices)

        total_loss = 0.0

        for graph_id in random_order:
            graph = loader.get_graph(int(graph_id))

            x, adjacency, y = prepare_graph(graph, device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x, adjacency)

            loss = criterion(
                logits.unsqueeze(0),
                y.unsqueeze(0)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_indices)

        val_metrics = evaluate(
            model, loader, val_indices, device
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": val_metrics,
                    "dataset": args.dataset,
                    "feature": args.feature
                },
                checkpoint_path
            )

            print("  Best checkpoint saved.")

        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print("Early stopping triggered.")
            break

    # Evaluate test data only using the best validation checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(
        model, loader, test_indices, device
    )

    results = {
        "dataset": args.dataset,
        "feature": args.feature,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "label_mapping": {
            "0": "unverified",
            "1": "unverified"
        }
    }

    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n========== FINAL TEST RESULTS ==========")
    print(json.dumps(results, indent=4))
    print("\nCheckpoint:", checkpoint_path)
    print("Metrics:", metrics_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="gossipcop",
        choices=["gossipcop", "politifact"]
    )

    parser.add_argument(
        "--feature",
        default="profile",
        choices=["profile", "content", "bert", "spacy"]
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)

    main(parser.parse_args())
