
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "distilbert"
    / "best_model"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FactlyPredictor:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"DistilBERT checkpoint not found: {MODEL_PATH}"
            )

        print(f"Loading FACTLY model on {DEVICE}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH)
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_PATH)
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.max_length = 256

        # ISOT training convention: 0 = Fake, 1 = Real
        self.labels = {
            0: "Fake",
            1: "Real"
        }

        print("FACTLY DistilBERT loaded successfully!")

    @torch.inference_mode()
    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide valid news text.")

        inputs = self.tokenizer(
            text.strip(),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_length
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = self.model(**inputs)

        probabilities = F.softmax(outputs.logits, dim=1)[0]

        predicted_id = int(torch.argmax(probabilities).item())

        confidence = float(probabilities[predicted_id].item())

        return {
            "prediction": self.labels[predicted_id],
            "confidence": round(confidence * 100, 2),
            "probabilities": {
                "Fake": round(float(probabilities[0]) * 100, 2),
                "Real": round(float(probabilities[1]) * 100, 2)
            },
            "model": "DistilBERT",
            "device": str(DEVICE)
        }


if __name__ == "__main__":

    predictor = FactlyPredictor()

    sample_text = """
    Scientists have announced a major discovery
    after conducting a new research study.
    """

    result = predictor.predict(sample_text)

    print("\nFACTLY Prediction")
    print("-" * 35)

    for key, value in result.items():
        print(f"{key}: {value}")
