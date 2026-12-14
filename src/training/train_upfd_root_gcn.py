
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN


# ---------------- CONFIGURATION ----------------

DATASET = "politifact"
FEATURE = "spacy"

EPOCHS = 40
PATIENCE = 8

HIDDEN_DIM = 128
DROPOUT = 0.5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

SEED = 42

CHECKPOINT_DIR = Path("checkpoints/upfd_root_gcn")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / f"{DATASET}_{FEATURE}_best.pt"
METRICS_PATH = CHECKPOINT_DIR / f"{DATASET}_{FEATURE}_metrics.json"


# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------- LOAD DATA ----------------

loader = UPFDLoader(DATASET, FEATURE)

train_ids = loader.get_split("train")
val_ids = loader.get_split("validation")
test_ids = loader.get_split("test")

print("\nDataset:", DATASET)
print("Feature:", FEATURE)
print("Train graphs:", len(train_ids))
print("Validation graphs:", len(val_ids))
print("Test graphs:", len(test_ids))


# ---------------- MODEL ----------------

sample_graph = loader.get_graph(int(train_ids[0]))
sample_x, _, _ = prepare_graph(sample_graph, device)

model = UPFDRootGCN(
    input_dim=sample_x.shape[1],
    hidden_dim=HIDDEN_DIM,
    num_classes=2,
    dropout=DROPOUT,
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

criterion = nn.CrossEntropyLoss()


# ---------------- EVALUATION ----------------

def evaluate(graph_ids):
    model.eval()

    all_targets = []
    all_predictions = []
    total_loss = 0.0

    with torch.no_grad():
        for graph_id in graph_ids:
            graph = loader.get_graph(int(graph_id))
            x, adjacency, target = prepare_graph(graph, device)

            logits = model(x, adjacency)
            loss = criterion(logits.unsqueeze(0), target.unsqueeze(0))

            prediction = logits.argmax(dim=0)

            total_loss += loss.item()
            all_targets.append(target.item())
            all_predictions.append(prediction.item())

    accuracy = accuracy_score(all_targets, all_predictions)
    precision = precision_score(
        all_targets, all_predictions,
        labels=[0, 1], average="macro", zero_division=0
    )
    recall = recall_score(
        all_targets, all_predictions,
        labels=[0, 1], average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        all_targets, all_predictions,
        labels=[0, 1], average="macro", zero_division=0
    )

    return {
        "loss": total_loss / len(graph_ids),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
    }


# ---------------- TRAINING ----------------

best_val_f1 = -1.0
best_epoch = 0
patience_counter = 0

print("\nStarting Root GCN training...\n")

for epoch in range(1, EPOCHS + 1):

    model.train()
    random.shuffle(train_ids)

    total_train_loss = 0.0

    for graph_id in train_ids:
        graph = loader.get_graph(int(graph_id))
        x, adjacency, target = prepare_graph(graph, device)

        optimizer.zero_grad()

        logits = model(x, adjacency)
        loss = criterion(logits.unsqueeze(0), target.unsqueeze(0))

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    train_loss = total_train_loss / len(train_ids)
    val_metrics = evaluate(val_ids)

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Acc: {val_metrics['accuracy']:.4f} | "
        f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
    )

    if val_metrics["macro_f1"] > best_val_f1:
        best_val_f1 = val_metrics["macro_f1"]
        best_epoch = epoch
        patience_counter = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_val_f1,
                "config": {
                    "dataset": DATASET,
                    "feature": FEATURE,
                    "hidden_dim": HIDDEN_DIM,
                    "dropout": DROPOUT,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                },
            },
            CHECKPOINT_PATH,
        )

        print("  -> Best checkpoint saved.")

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# ---------------- SAVE VALIDATION RESULTS ----------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False,
)

model.load_state_dict(checkpoint["model_state_dict"])

final_val_metrics = evaluate(val_ids)

results = {
    "dataset": DATASET,
    "feature": FEATURE,
    "architecture": "One-layer GCN + Global Max Pooling + Root Feature",
    "label_mapping": {
        "0": "unverified",
        "1": "unverified",
    },
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_val_f1,
    "validation_metrics": final_val_metrics,
    "test_evaluated": False,
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\n========== TRAINING COMPLETE ==========")
print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", round(best_val_f1, 4))
print("Validation accuracy:", round(final_val_metrics["accuracy"], 4))
print("Validation precision:", round(final_val_metrics["precision"], 4))
print("Validation recall:", round(final_val_metrics["recall"], 4))
print("Validation Macro-F1:", round(final_val_metrics["macro_f1"], 4))

print("\nCheckpoint:", CHECKPOINT_PATH)
print("Metrics:", METRICS_PATH)
print("\nTest set has NOT been evaluated.")
