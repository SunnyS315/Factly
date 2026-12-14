
from pathlib import Path
from collections import Counter
import re
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ---------------- CONFIG ----------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "processed" / "isot"
OUT = ROOT / "checkpoints" / "textcnn"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_VOCAB = 30000
MAX_LEN = 400
BATCH_SIZE = 32
EPOCHS = 5
EMBED_DIM = 128
PAD_ID = 0
UNK_ID = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ---------------- LOAD DATA ----------------
train_df = pd.read_csv(DATA / "train.csv").fillna("")
val_df = pd.read_csv(DATA / "validation.csv").fillna("")
test_df = pd.read_csv(DATA / "test.csv").fillna("")

def tokenize(text):
    return re.findall(r"\b\w+\b", str(text).lower())

print("Building vocabulary...")
counter = Counter()

for text in train_df["input_text"]:
    counter.update(tokenize(text))

vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}

for word, _ in counter.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)

with open(OUT / "vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f)

print("Vocabulary size:", len(vocab))

# ---------------- DATASET ----------------
class NewsDataset(Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["input_text"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        tokens = tokenize(self.texts[index])[:MAX_LEN]
        ids = [vocab.get(token, UNK_ID) for token in tokens]

        ids += [PAD_ID] * (MAX_LEN - len(ids))

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long)
        )

train_ds = NewsDataset(train_df)
val_ds = NewsDataset(val_df)
test_ds = NewsDataset(test_df)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=(device.type == "cuda")
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)

# ---------------- TEXT-CNN MODEL ----------------
class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, EMBED_DIM, padding_idx=PAD_ID
        )

        self.convs = nn.ModuleList([
            nn.Conv1d(EMBED_DIM, 96, kernel_size=k)
            for k in [3, 4, 5]
        ])

        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(96 * 3, 2)

    def forward(self, x):
        x = self.embedding(x)
        x = x.transpose(1, 2)

        features = []

        for conv in self.convs:
            y = torch.relu(conv(x))
            y = torch.max(y, dim=2).values
            features.append(y)

        x = torch.cat(features, dim=1)
        x = self.dropout(x)

        return self.fc(x)

model = TextCNN(len(vocab)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.001, weight_decay=1e-4
)

# ---------------- EVALUATION ----------------
def evaluate(loader):
    model.eval()
    actual, predicted = [], []
    total_loss = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item()

            predictions = logits.argmax(dim=1)
            actual.extend(y.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(actual, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )

    return total_loss / len(loader), accuracy, precision, recall, f1

# ---------------- TRAINING ----------------
best_val_f1 = -1

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    val_loss, val_acc, val_p, val_r, val_f1 = evaluate(val_loader)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train loss: {total_loss / len(train_loader):.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Validation macro-F1: {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), OUT / "best_model.pt")
        print("Best model saved.")

# ---------------- FINAL TEST ----------------
model.load_state_dict(
    torch.load(OUT / "best_model.pt", map_location=device)
)

test_loss, test_acc, test_p, test_r, test_f1 = evaluate(test_loader)

print("\n========== FINAL TEST RESULTS ==========")
print(f"Test loss:      {test_loss:.4f}")
print(f"Accuracy:       {test_acc:.4f}")
print(f"Macro precision: {test_p:.4f}")
print(f"Macro recall:    {test_r:.4f}")
print(f"Macro F1:        {test_f1:.4f}")

results = {
    "model": "TextCNN",
    "test_loss": test_loss,
    "accuracy": test_acc,
    "macro_precision": test_p,
    "macro_recall": test_r,
    "macro_f1": test_f1,
    "best_validation_macro_f1": best_val_f1
}

with open(OUT / "metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nModel and metrics saved in:", OUT)
