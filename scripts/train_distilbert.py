
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "processed" / "isot"
OUT = ROOT / "checkpoints" / "distilbert"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 3
LR = 2e-5
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

train_df = pd.read_csv(DATA / "train.csv").fillna("")
val_df = pd.read_csv(DATA / "validation.csv").fillna("")
test_df = pd.read_csv(DATA / "test.csv").fillna("")

print("Loading tokenizer:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class NewsDataset(Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["input_text"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = tokenizer(
            str(self.texts[idx]),
            max_length=MAX_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

train_loader = DataLoader(
    NewsDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    NewsDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    NewsDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Loading Transformer model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

optimizer = AdamW(model.parameters(), lr=LR)

total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)

scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

def evaluate(loader):
    model.eval()
    actual, predicted = [], []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(**batch)

            total_loss += outputs.loss.item()
            predictions = outputs.logits.argmax(dim=1)

            actual.extend(batch["labels"].cpu().tolist())
            predicted.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(actual, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    return total_loss / len(loader), accuracy, precision, recall, f1

best_val_f1 = -1

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            outputs = model(**batch)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()

    val_loss, val_acc, val_p, val_r, val_f1 = evaluate(val_loader)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train loss: {total_loss / len(train_loader):.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Validation macro-F1: {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        model.save_pretrained(OUT / "best_model")
        tokenizer.save_pretrained(OUT / "best_model")
        print("Best Transformer saved.")

# Final test
model = AutoModelForSequenceClassification.from_pretrained(
    OUT / "best_model"
).to(device)

test_loss, test_acc, test_p, test_r, test_f1 = evaluate(test_loader)

print("\n========== DISTILBERT TEST RESULTS ==========")
print(f"Test loss:       {test_loss:.4f}")
print(f"Accuracy:        {test_acc:.4f}")
print(f"Macro precision: {test_p:.4f}")
print(f"Macro recall:    {test_r:.4f}")
print(f"Macro F1:        {test_f1:.4f}")

results = {
    "model": "DistilBERT",
    "test_loss": test_loss,
    "accuracy": test_acc,
    "macro_precision": test_p,
    "macro_recall": test_r,
    "macro_f1": test_f1,
    "best_validation_macro_f1": best_val_f1
}

with open(OUT / "metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("Saved results to:", OUT)
