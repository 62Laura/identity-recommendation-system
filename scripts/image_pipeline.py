"""
image_pipeline.py -- Task 2: Image Data Collection and Processing

Expected folder layout (REPLACE the placeholder images with your team's
real photos before your final submission):

    data/images/<member_name>/neutral.jpg
    data/images/<member_name>/smiling.jpg
    data/images/<member_name>/surprised.jpg

For each image this script:
  1. Loads & (optionally) displays it
  2. Applies augmentations: rotation, horizontal flip, grayscale, brightness jitter
  3. Extracts features (color histogram + grayscale stats + edge density -- a
     lightweight stand-in for a full face-embedding network, good enough for
     a classical ML classifier) from every original + augmented image
  4. Writes everything to data/image_features.csv

Also creates one "unauthorized" sample (a face not in the registered set),
used later for the access-denied demo in Task 6.
"""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[1]
IMG_DIR = BASE / "data" / "images"
OUT_CSV = BASE / "data" / "image_features.csv"

EXPRESSIONS = ["neutral", "smiling", "surprised"]
IMG_SIZE = (200, 200)


def make_placeholder_face(save_path: Path, seed: int, expression: str):
    """Draws a simple synthetic 'face' so the pipeline is runnable before
    real team photos are added. DELETE the placeholder folders and add your
    own real neutral/smiling/surprised photos for the actual submission."""
    rng = np.random.RandomState(seed)
    img = Image.new("RGB", IMG_SIZE, tuple(rng.randint(180, 255, 3).tolist()))
    draw = ImageDraw.Draw(img)
    skin = tuple(rng.randint(150, 230, 3).tolist())
    draw.ellipse([40, 30, 160, 170], fill=skin, outline="black")
    draw.ellipse([65, 75, 85, 95], fill="black")   # left eye
    draw.ellipse([115, 75, 135, 95], fill="black")  # right eye
    if expression == "neutral":
        draw.line([80, 130, 120, 130], fill="black", width=4)
    elif expression == "smiling":
        draw.arc([70, 110, 130, 150], start=0, end=180, fill="black", width=4)
    else:  # surprised
        draw.ellipse([90, 115, 110, 145], outline="black", width=4)
    img.save(save_path)


def ensure_placeholder_data(members):
    exts = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    for member in members:
        folder = IMG_DIR / member
        folder.mkdir(parents=True, exist_ok=True)
        for expr in EXPRESSIONS:
            already_have = any((folder / f"{expr}{e}").exists() for e in exts)
            if not already_have:
                path = folder / f"{expr}.jpg"
                make_placeholder_face(path, seed=hash(member + expr) % (2**31), expression=expr)

    unauth_folder = IMG_DIR / "_unauthorized"
    unauth_folder.mkdir(parents=True, exist_ok=True)
    unauth_path = unauth_folder / "unknown.jpg"
    if not unauth_path.exists():
        make_placeholder_face(unauth_path, seed=999999, expression="neutral")


def augment_image(img: np.ndarray):
    """Returns dict of {augmentation_name: augmented_image}."""
    h, w = img.shape[:2]
    augmented = {}

    M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)
    augmented["rotated"] = cv2.warpAffine(img, M, (w, h))

    augmented["flipped"] = cv2.flip(img, 1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    augmented["grayscale"] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 2] = np.clip(hsv[..., 2] + 40, 0, 255)
    augmented["brighter"] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return augmented


def extract_features(img: np.ndarray) -> dict:
    """Classical-CV feature vector: color histogram + grayscale stats + edges."""
    img = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hist_b = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
    hist_r = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()
    hist = np.concatenate([hist_b, hist_g, hist_r])
    hist = hist / (hist.sum() + 1e-8)

    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.mean() / 255.0

    feats = {f"hist_{i}": v for i, v in enumerate(hist)}
    feats["gray_mean"] = gray.mean()
    feats["gray_std"] = gray.std()
    feats["edge_density"] = edge_density
    return feats


def build_image_features(members):
    ensure_placeholder_data(members)
    rows = []

    all_people = members + ["_unauthorized"]
    exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    for person in all_people:
        folder = IMG_DIR / person
        img_paths = sorted({p for ext in exts for p in folder.glob(ext)})
        for img_path in img_paths:
            expr = img_path.stem.lower()
            base_img = cv2.imread(str(img_path))
            if base_img is None:
                continue

            variants = {"original": base_img, **augment_image(base_img)}
            for aug_name, aug_img in variants.items():
                feats = extract_features(aug_img)
                feats.update({
                    "member": person,
                    "expression": expr,
                    "augmentation": aug_name,
                    "authorized": 0 if person == "_unauthorized" else 1,
                    "source_path": str(img_path),
                })
                rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Image features written to {OUT_CSV}  shape={df.shape}")
    return df


if __name__ == "__main__":
    MEMBERS = ["member_1", "member_2", "member_3", "member_4"]
    build_image_features(MEMBERS)
