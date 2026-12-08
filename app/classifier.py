import joblib
import numpy as np
from pathlib import Path
from app.preprocessor import clean_text

MODEL_PATH = Path("models/intent_pipeline.pkl")

# Load once at startup
pipeline = joblib.load(MODEL_PATH)
print(f"✅ Classifier loaded — {len(pipeline.classes_)} intents")


def predict_intent(text: str, threshold: float = 0.5) -> dict:
    """
    Returns intent + confidence.
    Falls back if confidence is below threshold.
    """
    clean  = clean_text(text)
    proba  = pipeline.predict_proba([clean])[0]
    conf   = float(np.max(proba))
    intent = pipeline.classes_[np.argmax(proba)]

    if conf < threshold:
        return {
            "intent":     "fallback",
            "confidence": round(conf, 4),
        }

    return {
        "intent":     intent,
        "confidence": round(conf, 4),
    }