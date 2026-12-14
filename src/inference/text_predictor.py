
import json
import re
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.models.text_classifiers import TextCNN, BiLSTM


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATHS = {
    "textcnn": ROOT / "checkpoints/textcnn",
    "bilstm": ROOT / "checkpoints/bilstm",
    "distilbert": ROOT / "checkpoints/distilbert/best_model",
    "liar": ROOT / "checkpoints/liar_distilbert/best_model",
    "xfact": ROOT / "checkpoints/xfact_distilbert/best_model",
}

LABELS = {
    "textcnn": {0: "fake", 1: "real"},
    "bilstm": {0: "fake", 1: "real"},
    "distilbert": {0: "fake", 1: "real"},
    "liar": {
        0: "pants-fire",
        1: "false",
        2: "barely-true",
        3: "half-true",
        4: "mostly-true",
        5: "true",
    },
    "xfact": {
        0: "false",
        1: "partly true/misleading",
        2: "true",
        3: "mostly true",
        4: "mostly false",
        5: "complicated/hard to categorise",
        6: "other",
    },
}

class TextPredictor:
    def __init__(self, model_name, device=None):
        if model_name not in MODEL_PATHS:
            raise ValueError(f"Unknown model: {model_name}")

        self.model_name = model_name
        self.path = MODEL_PATHS[model_name]
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = None
        self.tokenizer = None
        self.vocab = None

        self.max_length = {
            "textcnn": 400,
            "bilstm": 400,
            "distilbert": 256,
            "liar": 128,
            "xfact": 256,
        }[model_name]

        self._load_model()
    def _load_model(self):
        name = self.model_name

        if name in ("textcnn", "bilstm"):

            # Both models share the TextCNN vocabulary
            vocab_path = ROOT / "checkpoints" / "textcnn" / "vocab.json"

            with open(vocab_path, encoding="utf-8") as f:
                self.vocab = json.load(f)

            checkpoint_path = self.path / "best_model.pt"

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )

            if name == "textcnn":
                self.model = TextCNN(vocab_size=len(self.vocab))
            else:
                self.model = BiLSTM(vocab_size=len(self.vocab))

            self.model.load_state_dict(checkpoint, strict=True)

        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.path),
                local_files_only=True
            )

            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.path),
                local_files_only=True
            )

        self.model.to(self.device)
        self.model.eval()


    def _word_tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def _encode_words(self, text):
        tokens = self._word_tokenize(text)
        ids = [self.vocab.get(token, self.vocab["<UNK>"])
               for token in tokens[:self.max_length]]

        if not ids:
            ids = [self.vocab["<UNK>"]]

        length = len(ids)
        ids += [self.vocab["<PAD>"]] * (self.max_length - length)

        return torch.tensor([ids], dtype=torch.long, device=self.device), length

    @torch.inference_mode()
    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide non-empty text.")

        if self.model_name in ("textcnn", "bilstm"):
            input_ids, length = self._encode_words(text)

            if self.model_name == "bilstm":
                logits = self.model(
                    input_ids,
                    torch.tensor([length], dtype=torch.long)
                )
            else:
                logits = self.model(input_ids)

        else:
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            logits = self.model(**encoded).logits

        probabilities = torch.softmax(logits, dim=-1)[0]
        predicted_id = int(torch.argmax(probabilities).item())

        return {
            "model": self.model_name,
            "task": "claim" if self.model_name in ("liar", "xfact") else "article",
            "prediction": LABELS[self.model_name][predicted_id],
            "class_id": predicted_id,
            "confidence": round(float(probabilities[predicted_id].item()), 4),
            "probabilities": {
                LABELS[self.model_name][i]: round(float(p.item()), 4)
                for i, p in enumerate(probabilities)
            },
        }
