import json
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "stress_model.pkl"
SCHEMA_PATH = BASE_DIR / "models" / "schema.json"


def load_artifacts():
    if not MODEL_PATH.exists() or not SCHEMA_PATH.exists():
        raise FileNotFoundError(
           "models/stress_model.pkl or models/schema.json not found. "
           "Please run the notebook to save the model and schema first."
        )
    model = joblib.load(MODEL_PATH)
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return model, schema


def predict_stress(user_input: dict):
    """Validate input columns against saved schema and return prediction + probabilities."""
    model, schema = load_artifacts()
    feature_cols = schema["feature_columns"]

    missing = [col for col in feature_cols if col not in user_input]
    if missing:
        raise ValueError(f"Missing required inputs: {missing}")

    row = pd.DataFrame([{col: user_input[col] for col in feature_cols}])

    pred = int(model.predict(row)[0])
    prob_dict = {}

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(row)[0]
        classes = [int(c) for c in model.classes_]
        prob_dict = {cls: round(float(p), 3) for cls, p in zip(classes, proba)}

    return pred, prob_dict