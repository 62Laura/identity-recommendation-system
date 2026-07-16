"""
train_models.py -- Task 4: Model Creation

Trains three models and saves them to models/:

  1. face_model.pkl        -- predicts WHO a face belongs to (or "_unauthorized")
                               from data/image_features.csv
  2. voice_model.pkl       -- predicts WHO a voice belongs to (or "_unauthorized")
                               from data/audio_features.csv
  3. product_model.pkl     -- predicts the product category a customer will buy
                               from data/merged_dataset.csv

Each model is evaluated with Accuracy, weighted F1, and Log Loss, and a
confusion matrix / classification report is printed.
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

NON_FEATURE_COLS_IMG = ["member", "expression", "augmentation", "authorized", "source_path"]
NON_FEATURE_COLS_AUD = ["member", "phrase", "augmentation", "authorized", "source_path"]


def evaluate(name, y_test, y_pred, y_proba, classes):
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    try:
        ll = log_loss(y_test, y_proba, labels=classes)
    except Exception:
        ll = float("nan")
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.3f}   Weighted F1: {f1:.3f}   Log Loss: {ll:.3f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    return {"accuracy": acc, "f1_weighted": f1, "log_loss": ll}


def train_identity_model(csv_path, non_feature_cols, model_name, out_path):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=[c for c in non_feature_cols if c in df.columns])
    y = df["member"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    metrics = evaluate(model_name, y_test, y_pred, y_proba, clf.classes_)

    joblib.dump({"model": clf, "label_encoder": le, "feature_columns": list(X.columns)}, out_path)
    print(f"Saved -> {out_path}")
    return metrics


def train_product_model():
    df = pd.read_csv(DATA / "merged_dataset.csv")
    y = df["target_product_category"]
    X = df.drop(columns=["target_product_category", "customer_id"])
    X = X.select_dtypes(include=[np.number, "bool"])  # drop any stray non-numeric cols

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )

    if HAS_XGB:
        clf = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42
        )
    else:
        clf = RandomForestClassifier(n_estimators=300, random_state=42)

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    metrics = evaluate("Product Recommendation Model", y_test, y_pred, y_proba, np.unique(y_enc))

    out_path = MODELS / "product_model.pkl"
    joblib.dump({"model": clf, "label_encoder": le, "feature_columns": list(X.columns)}, out_path)
    print(f"Saved -> {out_path}")
    return metrics


if __name__ == "__main__":
    all_metrics = {}
    all_metrics["face_model"] = train_identity_model(
        DATA / "image_features.csv", NON_FEATURE_COLS_IMG,
        "Facial Recognition Model", MODELS / "face_model.pkl"
    )
    all_metrics["voice_model"] = train_identity_model(
        DATA / "audio_features.csv", NON_FEATURE_COLS_AUD,
        "Voiceprint Verification Model", MODELS / "voice_model.pkl"
    )
    all_metrics["product_model"] = train_product_model()

    with open(MODELS / "metrics_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nAll metrics saved to models/metrics_summary.json")
