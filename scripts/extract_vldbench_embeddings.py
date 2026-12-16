
"""
Extract cached text and image embeddings for VLDBench.

Input:
    data/splits/vldbench_publisher_split.csv

Output:
    datasets/processed/vldbench/embeddings/
        distilbert_text.npy
        clip_image.npy
        manifest.csv
        metadata.json
"""

import gc
import json
import hashlib
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from datasets import load_dataset
from PIL import Image
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    AutoModel,
    CLIPModel,
    CLIPProcessor,
)

ROOT = Path(__file__).resolve().parents[1]

SPLIT_FILE = ROOT / "data/splits/vldbench_publisher_split.csv"
OUTPUT_DIR = ROOT / "datasets/processed/vldbench/embeddings"

DATASET_NAME = "vector-institute/VLDBench"

TEXT_MODEL = "distilbert-base-uncased"
IMAGE_MODEL = "openai/clip-vit-base-patch32"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)

    return parser.parse_args()


def normalize_label(value):
    mapping = {
        "likely": ("Likely", 1),
        "unlikely": ("Unlikely", 0),
    }

    key = str(value).strip().lower()

    if key not in mapping:
        raise ValueError(f"Unexpected label: {value}")

    return mapping[key]


def make_text(headline, article):
    headline = "" if pd.isna(headline) else str(headline).strip()
    article = "" if pd.isna(article) else str(article).strip()

    if headline and article:
        return f"[HEADLINE] {headline} [ARTICLE] {article}"

    return headline or article


def load_aligned_data():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(SPLIT_FILE)

    split_df = pd.read_csv(
        SPLIT_FILE,
        dtype={"unique_id": str}
    )

    required = {"unique_id", "split"}

    if not required.issubset(split_df.columns):
        raise ValueError(
            f"Split CSV must contain {required}"
        )

    split_df["unique_id"] = (
        split_df["unique_id"].astype(str).str.strip()
    )

    if split_df["unique_id"].duplicated().any():
        raise ValueError("Duplicate IDs in split CSV")

    print("Loading VLDBench...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train"
    )

    required_columns = {
        "unique_id",
        "headline",
        "article_text",
        "image",
        "multimodal_label",
    }

    missing = required_columns - set(dataset.column_names)

    if missing:
        raise ValueError(
            f"Dataset missing columns: {missing}"
        )

    dataset_ids = [
        str(value).strip()
        for value in dataset["unique_id"]
    ]

    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("Duplicate dataset IDs found")

    id_to_index = {
        value: index
        for index, value in enumerate(dataset_ids)
    }

    requested_ids = split_df["unique_id"].tolist()

    missing_ids = [
        value for value in requested_ids
        if value not in id_to_index
    ]

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} split IDs missing from dataset"
        )

    indices = [
        id_to_index[value]
        for value in requested_ids
    ]

    aligned = dataset.select(indices)

    labels = [
        normalize_label(value)
        for value in aligned["multimodal_label"]
    ]

    manifest = split_df.copy()

    manifest["label_name"] = [
        item[0] for item in labels
    ]

    manifest["label"] = [
        item[1] for item in labels
    ]

    manifest["unique_id"] = manifest["unique_id"].astype(str)

    for column in (
        "outlet",
        "source_url",
        "canonical_link"
    ):
        if column in aligned.column_names:
            manifest[column] = aligned[column]

    return aligned, manifest


def get_autocast(device):

    if device.type == "cuda":
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        )

    from contextlib import nullcontext
    return nullcontext()


def extract_text_embeddings(
    dataset,
    output_path,
    device,
    batch_size,
    max_length
):

    print("\nExtracting DistilBERT embeddings...")

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)

    model = AutoModel.from_pretrained(
        TEXT_MODEL
    ).to(device)

    model.eval()

    count = len(dataset)
    dimension = model.config.hidden_size

    embeddings = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(count, dimension)
    )

    for start in tqdm(
        range(0, count, batch_size),
        desc="Text"
    ):

        end = min(start + batch_size, count)

        batch = dataset.select(
            range(start, end)
        )

        texts = [
            make_text(head, body)
            for head, body in zip(
                batch["headline"],
                batch["article_text"]
            )
        ]

        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        tokens = {
            key: value.to(device)
            for key, value in tokens.items()
        }

        with torch.inference_mode():

            with get_autocast(device):

                output = model(**tokens)

                hidden = output.last_hidden_state

                mask = (
                    tokens["attention_mask"]
                    .unsqueeze(-1)
                    .to(hidden.dtype)
                )

                pooled = (
                    (hidden * mask).sum(dim=1)
                    / mask.sum(dim=1).clamp(min=1)
                )

                pooled = F.normalize(
                    pooled.float(),
                    p=2,
                    dim=1
                )

        embeddings[start:end] = (
            pooled.cpu().numpy()
        )

    embeddings.flush()

    del model, tokenizer, embeddings

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return count, dimension


def extract_image_embeddings(
    dataset,
    output_path,
    device,
    batch_size
):

    print("\nExtracting CLIP image embeddings...")

    processor = CLIPProcessor.from_pretrained(
        IMAGE_MODEL
    )

    model = CLIPModel.from_pretrained(
        IMAGE_MODEL
    ).to(device)

    model.eval()

    count = len(dataset)
    dimension = model.config.projection_dim

    embeddings = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(count, dimension)
    )

    for start in tqdm(
        range(0, count, batch_size),
        desc="Images"
    ):

        end = min(start + batch_size, count)

        batch = dataset.select(
            range(start, end)
        )

        images = []

        for index, image in enumerate(batch["image"]):

            if image is None:
                raise ValueError(
                    f"Missing image: {batch['unique_id'][index]}"
                )

            if not isinstance(image, Image.Image):
                raise TypeError(
                    f"Invalid image: {batch['unique_id'][index]}"
                )

            images.append(image.convert("RGB"))

        inputs = processor(
            images=images,
            return_tensors="pt"
        )

        pixel_values = inputs[
            "pixel_values"
        ].to(device)

        with torch.inference_mode():

            with get_autocast(device):

                vision_output = model.vision_model(
                    pixel_values=pixel_values
                )

                projected = model.visual_projection(
                    vision_output.pooler_output
                )

                projected = F.normalize(
                    projected.float(),
                    p=2,
                    dim=1
                )

        embeddings[start:end] = (
            projected.cpu().numpy()
        )

    embeddings.flush()

    del model, processor, embeddings

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return count, dimension


def main():

    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    dataset, manifest = load_aligned_data()

    text_path = OUTPUT_DIR / "distilbert_text.npy"
    image_path = OUTPUT_DIR / "clip_image.npy"

    manifest_path = OUTPUT_DIR / "manifest.csv"
    metadata_path = OUTPUT_DIR / "metadata.json"

    text_count, text_dim = extract_text_embeddings(
        dataset,
        text_path,
        device,
        args.batch_size,
        args.max_length
    )

    image_count, image_dim = extract_image_embeddings(
        dataset,
        image_path,
        device,
        args.batch_size
    )

    if not (
        text_count == image_count == len(manifest)
    ):
        raise RuntimeError("Embedding alignment failure")

    manifest.insert(
        0,
        "embedding_index",
        np.arange(len(manifest))
    )

    manifest.to_csv(
        manifest_path,
        index=False
    )

    split_hash = hashlib.sha256(
        SPLIT_FILE.read_bytes()
    ).hexdigest()

    metadata = {
        "dataset": DATASET_NAME,
        "records": len(manifest),
        "split_sha256": split_hash,
        "split_counts": (
            manifest["split"].value_counts().to_dict()
        ),
        "label_counts": (
            manifest["label_name"].value_counts().to_dict()
        ),
        "label_mapping": {
            "Unlikely": 0,
            "Likely": 1
        },
        "text": {
            "model": TEXT_MODEL,
            "input": "headline + article_text",
            "pooling": "attention-mask mean pooling",
            "dimension": text_dim,
            "normalized": True,
            "file": text_path.name
        },
        "image": {
            "model": IMAGE_MODEL,
            "feature": "projected vision embedding",
            "dimension": image_dim,
            "normalized": True,
            "file": image_path.name
        },
        "batch_size": args.batch_size,
        "device": str(device)
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nExtraction completed.")
    print("Text embeddings:", (text_count, text_dim))
    print("Image embeddings:", (image_count, image_dim))
    print("Manifest:", manifest_path)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()
