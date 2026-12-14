
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = ROOT / "datasets/processed/fusion/fusion_index.csv"
OUTPUT_DIR = ROOT / "datasets/processed/fusion/text_embeddings"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class TitleDataset(Dataset):

    def __init__(self, titles, tokenizer):
        self.encodings = tokenizer(
            titles,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        return {
            key: value[index]
            for key, value in self.encodings.items()
        }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INDEX_PATH)

    print("Records:", len(df))
    print("Device:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)

    model.eval()

    dataset = TitleDataset(
        df["title"].fillna("").astype(str).tolist(),
        tokenizer
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=(DEVICE.type == "cuda")
    )

    embeddings = []

    with torch.inference_mode():

        for batch in tqdm(loader, desc="Encoding titles"):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(**batch)

            # Attention-mask-aware mean pooling.
            hidden = outputs.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)

            pooled = (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )

            embeddings.append(
                pooled.float().cpu().numpy()
            )

    embeddings = np.concatenate(embeddings, axis=0)

    output_path = OUTPUT_DIR / "distilbert_title_embeddings.npy"
    np.save(output_path, embeddings)

    metadata = {
        "model": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "pooling": "attention_mask_mean",
        "records": len(df),
        "embedding_dimension": int(embeddings.shape[1]),
        "source": str(INDEX_PATH)
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\nExtraction complete.")
    print("Embedding shape:", embeddings.shape)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
