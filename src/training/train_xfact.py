
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "processed" / "x_fact"
SAVE_DIR = ROOT / "checkpoints" / "xfact_distilbert"
RESULT_DIR = ROOT / "results" / "xfact_distilbert"

MODEL_NAME = "distilbert-base-multilingual-cased"

LABELS = [
    "false",
    "partly true/misleading",
    "true",
    "mostly true",
    "mostly false",
    "complicated/hard to categorise",
    "other"
]

LABEL_TO_ID = {
    label: index for index, label in enumerate(LABELS)
}

MAX_LENGTH = 256
BATCH_SIZE = 8
GRAD_ACCUMULATION = 2
EPOCHS = 5
LEARNING_RATE = 2e-5
PATIENCE = 2
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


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

    df = pd.read_parquet(path)

    df["claim"] = df["claim"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    df["language"] = df["language"].fillna("unknown").astype(str)

    df = df[
        (df["claim"] != "") &
        (df["label"].isin(LABEL_TO_ID))
    ].copy()

    df["label_id"] = df["label"].map(LABEL_TO_ID)

    print(f"{filename}: {len(df)} records")

    return df.reset_index(drop=True)


# ---------------- PYTORCH DATASET ----------------

class XFactDataset(Dataset):

    def __init__(self, dataframe, tokenizer):

        self.labels = dataframe["label_id"].tolist()
        self.languages = dataframe["language"].tolist()

        self.encodings = tokenizer(
            dataframe["claim"].tolist(),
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

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actual,
            predictions,
            labels=list(range(len(LABELS))),
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "actual": actual,
        "predictions": predictions
    }


def evaluate_by_language(model, dataframe, tokenizer):

    results = {}

    for language in sorted(dataframe["language"].unique()):

        subset = dataframe[
            dataframe["language"] == language
        ].reset_index(drop=True)

        dataset = XFactDataset(subset, tokenizer)

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        metrics = evaluate(model, loader)

        results[language] = {
            "records": len(subset),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"]
        }

    return results


# ---------------- RESULT FORMATTING ----------------

def prepare_report(metrics):

    return {
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "confusion_matrix": confusion_matrix(
            metrics["actual"],
            metrics["predictions"],
            labels=list(range(len(LABELS)))
        ).tolist(),
        "classification_report": classification_report(
            metrics["actual"],
            metrics["predictions"],
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            output_dict=True,
            zero_division=0
        )
    }


# ---------------- MAIN TRAINING ----------------

def main():

    set_seed(SEED)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Model:", MODEL_NAME)

    print("\nLoading X-FACT datasets...")

    train_df = load_split("train_leakage_controlled.parquet")
    dev_df = load_split("dev_original.parquet")
    test_df = load_split("test_original.parquet")
    ood_df = load_split("ood_original.parquet")
    zero_df = load_split("zeroshot_original.parquet")

    print("\nLabel mapping:")
    print(LABEL_TO_ID)

    print("\nLoading multilingual tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = XFactDataset(train_df, tokenizer)
    dev_dataset = XFactDataset(dev_df, tokenizer)
    test_dataset = XFactDataset(test_df, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nLoading multilingual classification model...")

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

    best_dev_f1 = -1.0
    patience_counter = 0
    history = []

    print("\nStarting X-FACT training...\n")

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

        dev_metrics = evaluate(model, dev_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Dev Accuracy: {dev_metrics['accuracy']:.4f} | "
            f"Dev Macro-F1: {dev_metrics['macro_f1']:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_metrics["macro_f1"]
        })

        if dev_metrics["macro_f1"] > best_dev_f1:

            best_dev_f1 = dev_metrics["macro_f1"]
            patience_counter = 0

            model.save_pretrained(SAVE_DIR / "best_model")
            tokenizer.save_pretrained(SAVE_DIR / "best_model")

            print("Best checkpoint saved.")

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    # ---------------- FINAL EVALUATION ----------------

    print("\nLoading best checkpoint...")

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(
        SAVE_DIR / "best_model"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        SAVE_DIR / "best_model"
    ).to(DEVICE)

    print("\nEvaluating standard test split...")

    test_metrics = evaluate(model, test_loader)

    print("\nX-FACT TEST RESULTS")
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

    # Separate evaluation datasets
    extra_results = {}

    for name, dataframe in [
        ("ood", ood_df),
        ("zero_shot", zero_df)
    ]:

        print(f"\nEvaluating {name} split...")

        dataset = XFactDataset(dataframe, tokenizer)

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        metrics = evaluate(model, loader)

        extra_results[name] = prepare_report(metrics)

        extra_results[name]["language_metrics"] = (
            evaluate_by_language(model, dataframe, tokenizer)
        )

        print(
            f"{name} Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f}"
        )

    result = {
        "dataset": "X-FACT",
        "model": MODEL_NAME,
        "labels": LABELS,
        "label_to_id": LABEL_TO_ID,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "best_dev_macro_f1": best_dev_f1,
        "test": prepare_report(test_metrics),
        "ood": extra_results["ood"],
        "zero_shot": extra_results["zero_shot"],
        "training_history": history
    }

    with open(
        RESULT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\nResults saved to:", RESULT_DIR)
    print("X-FACT training and evaluation completed!")


if __name__ == "__main__":
    main()
