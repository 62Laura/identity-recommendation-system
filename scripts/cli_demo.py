"""
cli_demo.py -- Task 6: System Demonstration

Command-line simulation of the full flow described in the assignment diagram:

  user -> face recognition -> [denied] or -> voice verification
       -> [denied] or -> product recommendation model -> prediction shown

Usage:
    python cli_demo.py --image path/to/face.jpg --audio path/to/voice.wav --customer_id 5
    python cli_demo.py --demo authorized      # runs a canned authorized flow
    python cli_demo.py --demo unauthorized    # runs a canned "access denied" flow
"""
import argparse
import cv2
import joblib
import librosa
import numpy as np
import pandas as pd
from pathlib import Path

try:
    from image_pipeline import extract_features as extract_image_features, IMG_DIR
    from audio_pipeline import extract_features as extract_audio_features, AUDIO_DIR, SR
except ImportError:
    from scripts.image_pipeline import extract_features as extract_image_features, IMG_DIR
    from scripts.audio_pipeline import extract_features as extract_audio_features, AUDIO_DIR, SR

BASE = Path(__file__).resolve().parents[1]
MODELS = BASE / "models"
DATA = BASE / "data"

FACE_CONFIDENCE_THRESHOLD = 0.5
VOICE_CONFIDENCE_THRESHOLD = 0.5


def load_bundle(path):
    return joblib.load(path)


def predict_identity(bundle, feats: dict):
    model, le, cols = bundle["model"], bundle["label_encoder"], bundle["feature_columns"]
    row = pd.DataFrame([{c: feats.get(c, 0.0) for c in cols}])
    proba = model.predict_proba(row)[0]
    pred_idx = int(np.argmax(proba))
    pred_label = le.inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx])
    return pred_label, confidence


def run_face_check(image_path):
    bundle = load_bundle(MODELS / "face_model.pkl")
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    feats = extract_image_features(img)
    label, conf = predict_identity(bundle, feats)
    is_known = (label != "_unauthorized") and (conf >= FACE_CONFIDENCE_THRESHOLD)
    print(f"[Face Recognition] predicted='{label}'  confidence={conf:.2f}  "
          f"-> {'MATCH' if is_known else 'NO MATCH'}")
    return is_known, label, conf


def run_voice_check(audio_path, expected_member):
    bundle = load_bundle(MODELS / "voice_model.pkl")
    y, sr = librosa.load(str(audio_path), sr=SR)
    feats = extract_audio_features(y, sr)
    label, conf = predict_identity(bundle, feats)
    is_match = (label == expected_member) and (conf >= VOICE_CONFIDENCE_THRESHOLD)
    print(f"[Voice Verification] predicted='{label}'  confidence={conf:.2f}  "
          f"-> {'MATCH' if is_match else 'NO MATCH'}")
    return is_match, label, conf


def run_product_recommendation(customer_id: int):
    bundle = load_bundle(MODELS / "product_model.pkl")
    df = pd.read_csv(DATA / "merged_dataset.csv")
    row = df[df["customer_id"] == customer_id]
    if row.empty:
        print(f"[Product Model] No record found for customer_id={customer_id}")
        return None
    model, le, cols = bundle["model"], bundle["label_encoder"], bundle["feature_columns"]
    X = row[cols]
    pred_idx = model.predict(X)[0]
    pred_label = le.inverse_transform([pred_idx])[0]
    print(f"[Product Recommendation] customer_id={customer_id} -> recommended category: '{pred_label}'")
    return pred_label


def full_flow(image_path, audio_path, customer_id):
    print("\n--- STEP 1: Face Recognition ---")
    face_ok, face_label, _ = run_face_check(image_path)
    if not face_ok:
        print(">>> ACCESS DENIED at face recognition step.\n")
        return

    print("\n--- STEP 2: Voice Verification ---")
    voice_ok, _, _ = run_voice_check(audio_path, expected_member=face_label)
    if not voice_ok:
        print(">>> ACCESS DENIED at voice verification step.\n")
        return

    print("\n--- STEP 3: Product Recommendation ---")
    run_product_recommendation(customer_id)
    print(">>> ACCESS GRANTED -- transaction simulated successfully.\n")


def canned_demo(kind: str):
    if kind == "authorized":
        member = "member_1"
        image_path = next((IMG_DIR / member).glob("neutral.*"))
        audio_path = next((AUDIO_DIR / member).glob("phrase1.*"))
        print(f"Running AUTHORIZED demo for '{member}'")
        full_flow(image_path, audio_path, customer_id=1)
    else:
        print("Running UNAUTHORIZED demo (unknown face + unknown voice)")
        image_path = IMG_DIR / "_unauthorized" / "unknown.jpg"
        audio_path = AUDIO_DIR / "_unauthorized" / "unknown.wav"
        full_flow(image_path, audio_path, customer_id=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Identity + Recommendation system CLI demo")
    parser.add_argument("--image", type=str, help="Path to a face image")
    parser.add_argument("--audio", type=str, help="Path to a voice sample")
    parser.add_argument("--customer_id", type=int, help="Customer ID for the recommendation step")
    parser.add_argument("--demo", choices=["authorized", "unauthorized"],
                         help="Run a canned demo instead of passing files manually")
    args = parser.parse_args()

    if args.demo:
        canned_demo(args.demo)
    elif args.image and args.audio and args.customer_id is not None:
        full_flow(args.image, args.audio, args.customer_id)
    else:
        parser.print_help()
