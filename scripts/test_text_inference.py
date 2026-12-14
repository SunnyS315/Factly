import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.text_predictor import TextPredictor

samples = {
    "textcnn": "The government announced a new public welfare scheme.",
    "bilstm": "The government announced a new public welfare scheme.",
    "distilbert": "The government announced a new public welfare scheme.",
    "liar": "The government has reduced unemployment by fifty percent.",
    "xfact": "সরকার নতুন একটি জনকল্যাণ প্রকল্প ঘোষণা করেছে।",
}

for name, text in samples.items():
    print("\n" + "=" * 55)
    print("Loading:", name)

    try:
        predictor = TextPredictor(name)
        result = predictor.predict(text)
        print(result)

        del predictor

        if __import__("torch").cuda.is_available():
            __import__("torch").cuda.empty_cache()

    except Exception as e:
        print("FAILED:", repr(e))
