
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "raw" / "liar"
SAVE_DIR = ROOT / "checkpoints" / "liar_distilbert"
RESULT_DIR = ROOT / "results" / "liar_distilbert"

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 4
LEARNING_RATE = 2e-5
GRAD_ACCUMULATION = 2
PATIENCE = 2
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABELS = [
    "pants-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true"
]

LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

COLUMNS = [
    "id", "label", "statement", "subject", "speaker",
    "speaker_job_title", "state_info", "party_affiliation",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts", "context"
]


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- DATA LOADING ----------------

def load_split(filename):

    path = DATA_DIR / filename

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=COLUMNS,
        keep_default_na=False
    )

    df["statement"] = df["statement"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    df = df[
        (df["statement"] != "") &
        (df["label"].isin(LABEL_TO_ID))
    ].copy()

    df["label_id"] = df["label"].map(LABEL_TO_ID)

    print(f"{filename}: {len(df)} records")

    return df


# ---------------- DATASET ----------------

class LIARDataset(Dataset):

    def __init__(self, dataframe, tokenizer):

        self.texts = dataframe["statement"].tolist()
        self.labels = dataframe["label_id"].tolist()

        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


# ---------------- EVALUATION ----------------

@torch.inference_mode()
def evaluate(model, loader):

    model.eval()

    predictions = []
    actual = []

    for batch in loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        preds = torch.argmax(outputs.logits, dim=1)

        predictions.extend(preds.cpu().tolist())
        actual.extend(batch["labels"].tolist())

    accuracy = accuracy_score(actual, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actual,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "actual": actual,
        "predictions": predictions
    }


# ---------------- MAIN TRAINING ----------------

def main():

    set_seed(SEED)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading LIAR dataset...")

    train_df = load_split("train.tsv")
    valid_df = load_split("valid.tsv")
    test_df = load_split("test.tsv")

    print("\nLabel mapping:")
    print(LABEL_TO_ID)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = LIARDataset(train_df, tokenizer)
    valid_dataset = LIARDataset(valid_df, tokenizer)
    test_dataset = LIARDataset(test_df, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    print("\nLoading DistilBERT...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id=LABEL_TO_ID
    )

    model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_val_f1 = -1.0
    patience_counter = 0
    history = []

    print("\nStarting LIAR training...\n")

    for epoch in range(EPOCHS):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0

        for step, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss / GRAD_ACCUMULATION

            scaler.scale(loss).backward()

            total_loss += loss.item() * GRAD_ACCUMULATION

            if (
                (step + 1) % GRAD_ACCUMULATION == 0
                or (step + 1) == len(train_loader)
            ):

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        train_loss = total_loss / len(train_loader)

        val_metrics = evaluate(model, valid_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"]
        })

        if val_metrics["macro_f1"] > best_val_f1:

            best_val_f1 = val_metrics["macro_f1"]
            patience_counter = 0

            model.save_pretrained(SAVE_DIR / "best_model")
            tokenizer.save_pretrained(SAVE_DIR / "best_model")

            print("Best model saved.")

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    # Load best validation checkpoint for final test evaluation
    print("\nLoading best checkpoint for test evaluation...")

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    model = AutoModelForSequenceClassification.from_pretrained(
        SAVE_DIR / "best_model"
    ).to(DEVICE)

    test_metrics = evaluate(model, test_loader)

    print("\nFINAL LIAR TEST RESULTS")
    print("-" * 45)

    print("Accuracy:", round(test_metrics["accuracy"], 4))
    print("Macro Precision:", round(test_metrics["macro_precision"], 4))
    print("Macro Recall:", round(test_metrics["macro_recall"], 4))
    print("Macro F1:", round(test_metrics["macro_f1"], 4))

    print("\nClassification Report:")

    print(classification_report(
        test_metrics["actual"],
        test_metrics["predictions"],
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        test_metrics["actual"],
        test_metrics["predictions"],
        labels=list(range(len(LABELS)))
    ))

    result = {
        "dataset": "LIAR",
        "model": MODEL_NAME,
        "labels": LABELS,
        "label_to_id": LABEL_TO_ID,
        "seed": SEED,
        "best_validation_macro_f1": best_val_f1,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_precision": test_metrics["macro_precision"],
        "test_macro_recall": test_metrics["macro_recall"],
        "test_macro_f1": test_metrics["macro_f1"],
        "confusion_matrix": confusion_matrix(
            test_metrics["actual"],
            test_metrics["predictions"],
            labels=list(range(len(LABELS)))
        ).tolist(),
        "history": history
    }

    with open(
        RESULT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=4)

    print("\nResults saved to:", RESULT_DIR)
    print("LIAR training completed!")


if __name__ == "__main__":
    main()
