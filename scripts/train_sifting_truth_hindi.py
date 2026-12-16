"""
FACTLY 2.0 — Hindi Sifting Truth transformer baseline.

Run from repository root:
    python scripts/train_sifting_truth_hindi.py --experiment fresh
    python scripts/train_sifting_truth_hindi.py --experiment xfact
    python scripts/train_sifting_truth_hindi.py --experiment both

Uses the audited OneIndia pixel-hash grouped split. Does not modify source data
or existing checkpoints.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "external" / "sifting_truth" / "DATASET.csv"
SPLIT_PATH = ROOT / "reports" / "sifting_truth_split_feasibility" / "oneindia_grouped_split_membership.csv"
XFACT_PATH = ROOT / "checkpoints" / "xfact_distilbert" / "best_model"
BASE_MODEL = "distilbert-base-multilingual-cased"

MAX_LENGTH = 512
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
PATIENCE = 2
SEED = 42
LABEL2ID = {"झूठ": 0, "सच": 1}
ID2LABEL = {0: "झूठ", 1: "सच"}
EXPECTED_COUNTS = {"train": 2517, "validation": 560, "test": 538}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_key(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def load_data() -> dict[str, pd.DataFrame]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(f"Split file not found: {SPLIT_PATH}")

    data = pd.read_csv(DATA_PATH)
    split = pd.read_csv(SPLIT_PATH)

    required_data = {"Article_url", "Image_link", "Results", "News_description"}
    required_split = {"Article_url", "Image_link", "image_hash", "publisher", "label", "split"}
    if missing := required_data - set(data.columns):
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    if missing := required_split - set(split.columns):
        raise ValueError(f"Split file missing columns: {sorted(missing)}")

    keys = ["Article_url", "Image_link"]
    for frame in (data, split):
        for col in keys:
            frame[col] = clean_key(frame[col])

    if split.duplicated(keys).any():
        raise ValueError("Split membership has duplicate Article_url + Image_link keys.")

    # Ensure membership labels agree with the source dataset before using either.
    split["label"] = split["label"].astype(str).str.strip()
    split["split"] = split["split"].astype(str).str.strip().str.lower()
    allowed_splits = {"train", "validation", "test"}
    if not set(split["split"].unique()).issubset(allowed_splits):
        raise ValueError(f"Unexpected split names: {split['split'].unique().tolist()}")
    if not set(split["label"].unique()).issubset(LABEL2ID):
        raise ValueError(f"Unexpected split labels: {split['label'].unique().tolist()}")

    merged = data.merge(
        split[keys + ["image_hash", "publisher", "label", "split"]],
        on=keys,
        how="inner",
        validate="many_to_one",
        suffixes=("_source", "_membership"),
    )
    if len(merged) != len(split):
        raise ValueError(
            f"Split has {len(split)} rows but only {len(merged)} matched dataset rows. "
            "Stop: membership-to-dataset mapping is incomplete."
        )

    source_labels = merged["Results"].astype(str).str.strip()
    membership_labels = merged["label"].astype(str).str.strip()
    mismatches = source_labels != membership_labels
    if mismatches.any():
        examples = merged.loc[mismatches, keys + ["Results", "label"]].head(5)
        raise ValueError(
            "Source labels disagree with split membership labels:\n"
            + examples.to_string(index=False)
        )

    if not merged["publisher"].astype(str).str.lower().eq("hindi.oneindia.com").all():
        raise ValueError("The split includes records outside hindi.oneindia.com.")

    # All rows sharing an image hash must remain in one partition.
    hash_split_counts = merged.groupby("image_hash")["split"].nunique()
    if (hash_split_counts > 1).any():
        raise ValueError("Pixel-hash leakage detected: an image hash spans multiple splits.")

    merged["label_id"] = merged["label"].map(LABEL2ID).astype(int)
    merged["text"] = merged["News_description"].fillna("").astype(str).str.strip()
    if (merged["text"].str.len() == 0).any():
        raise ValueError("Empty News_description records found in the frozen split.")

    result = {}
    for name in ("train", "validation", "test"):
        part = merged.loc[merged["split"] == name].copy().reset_index(drop=True)
        result[name] = part
        print(
            f"{name:10s}: {len(part):4d} records | "
            f"labels={part['label'].value_counts().to_dict()} | "
            f"unique image hashes={part['image_hash'].nunique()}"
        )

    actual = {name: len(part) for name, part in result.items()}
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Expected split sizes {EXPECTED_COUNTS}, got {actual}.")
    return result


class ArticleDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.labels[index],
        }


def make_dataset(frame, tokenizer, split_name):
    texts = frame["text"].tolist()
    token_lengths = []
    for start in range(0, len(texts), 24):
        batch = tokenizer(
            texts[start:start + 24],
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        token_lengths.extend(len(x) for x in batch["input_ids"])
    truncated = sum(length > MAX_LENGTH for length in token_lengths)
    truncation_stats = {
        "records": len(token_lengths),
        "over_512_tokens": int(truncated),
        "truncation_rate": float(truncated / len(token_lengths)),
        "max_untruncated_tokens": int(max(token_lengths)),
        "median_untruncated_tokens": float(np.median(token_lengths)),
    }
    print(
        f"  {split_name} truncation: {truncated}/{len(token_lengths)} "
        f"({truncated / len(token_lengths):.1%}) exceed {MAX_LENGTH} tokens"
    )
    encodings = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    return ArticleDataset(encodings, frame["label_id"].tolist()), truncation_stats


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
            probabilities = torch.softmax(outputs.logits.float(), dim=1)[:, 1]
            predictions = outputs.logits.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
            y_prob.extend(probabilities.cpu().tolist())

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix_labels_order": ["झूठ", "सच"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=["झूठ", "सच"],
            output_dict=True, zero_division=0,
        ),
    }
    if len(set(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))

    predictions = pd.DataFrame({
        "true_label_id": y_true,
        "true_label": [ID2LABEL[x] for x in y_true],
        "predicted_label_id": y_pred,
        "predicted_label": [ID2LABEL[x] for x in y_pred],
        "probability_sach": y_prob,
    })
    return metrics, predictions


def run_experiment(experiment, splits):
    seed_everything(SEED)
    if experiment == "fresh":
        model_source = BASE_MODEL
        output_dir = ROOT / "checkpoints" / "sifting_truth_hindi" / "multilingual_baseline"
        results_dir = ROOT / "results" / "sifting_truth_hindi" / "multilingual_baseline"
        local_only = False
    else:
        model_source = str(XFACT_PATH)
        output_dir = ROOT / "checkpoints" / "sifting_truth_hindi" / "xfact_transfer"
        results_dir = ROOT / "results" / "sifting_truth_hindi" / "xfact_transfer"
        local_only = True
        if not XFACT_PATH.is_dir():
            raise FileNotFoundError(f"X-FACT checkpoint not found: {XFACT_PATH}")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 68}\nEXPERIMENT: {experiment.upper()}\nModel source: {model_source}")
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)

    datasets, truncation = {}, {}
    for name, frame in splits.items():
        datasets[name], truncation[name] = make_dataset(frame, tokenizer, name)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(datasets["validation"], batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin)
    test_loader = DataLoader(datasets["test"], batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin)

    # ignore_mismatched_sizes deliberately replaces the source 7-class head.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        local_files_only=local_only,
    )
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Fixed, train-only class weights; identical protocol for both experiments.
    class_counts = np.bincount(splits["train"]["label_id"].to_numpy(), minlength=2)
    class_weights = len(splits["train"]) / (2.0 * class_counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    print(f"Training counts [झूठ, सच]: {class_counts.tolist()}")
    print(f"Loss weights [झूठ, सच]: {class_weights.tolist()}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_val_f1, best_epoch, no_improve = -1.0, 0, 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                output = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                loss = criterion(output.logits.float(), labels)
                scaled_loss = loss / GRAD_ACCUM_STEPS
            scaler.scale(scaled_loss).backward()
            total_loss += loss.item()

            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        val_metrics, _ = evaluate(model, val_loader, device)
        train_loss = total_loss / max(1, len(train_loader))
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_macro_f1": val_metrics["macro_f1"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_metrics": val_metrics,
        })
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={train_loss:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_accuracy={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1, best_epoch, no_improve = val_metrics["macro_f1"], epoch, 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print("  Saved best validation checkpoint.")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopping.")
                break

    # Test is evaluated once, using the checkpoint selected on validation only.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    best_model.to(device)
    test_metrics, test_predictions = evaluate(best_model, test_loader, device)
    test_predictions.insert(0, "Article_url", splits["test"]["Article_url"].tolist())
    test_predictions.insert(1, "Image_link", splits["test"]["Image_link"].tolist())

    summary = {
        "experiment": experiment,
        "model_source": model_source,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "training_config": {
            "seed": SEED,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
            "max_epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "early_stopping_patience": PATIENCE,
            "loss": "class-weighted cross entropy; weights computed on train only",
            "input": "News_description",
            "labels": LABEL2ID,
            "truncation_stats": truncation,
        },
        "history": history,
    }
    with open(results_dir / "experiment_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    test_predictions.to_csv(
        results_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([
        {key: row[key] for key in ("epoch", "train_loss", "validation_macro_f1", "validation_accuracy")}
        for row in history
    ]).to_csv(results_dir / "training_history.csv", index=False)

    print("\nHELD-OUT TEST METRICS")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"Checkpoint: {output_dir}")
    print(f"Results: {results_dir}")
    del best_model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["fresh", "xfact", "both"], default="fresh")
    args = parser.parse_args()

    print("Loading and validating OneIndia pixel-hash grouped split...")
    splits = load_data()
    selected = ["fresh", "xfact"] if args.experiment == "both" else [args.experiment]
    for experiment in selected:
        run_experiment(experiment, splits)


if __name__ == "__main__":
    main()
