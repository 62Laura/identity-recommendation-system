"""
generate_sample_data.py
------------------------
Creates placeholder versions of `customer_social_profiles.csv` and
`customer_transactions.csv` that match the schema you'll get when you export
the two Google Sheets provided in the assignment.

USE THIS ONLY AS A FALLBACK. Replace the files in data/raw/ with your real
exported CSVs (Sheet -> File -> Download -> Comma Separated Values) as soon
as you have them, then just re-run scripts/data_merge.py -- everything
downstream (feature engineering, model training) stays the same.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)
N_CUSTOMERS = 300

def generate_social_profiles(n=N_CUSTOMERS):
    platforms = ["Instagram", "TikTok", "Facebook", "Twitter/X", "YouTube"]
    df = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "social_media_platform": np.random.choice(platforms, n),
        "followers": np.random.randint(50, 50000, n),
        "following": np.random.randint(20, 3000, n),
        "posts_count": np.random.randint(1, 2000, n),
        "avg_likes": np.random.randint(0, 5000, n),
        "avg_comments": np.random.randint(0, 500, n),
        "engagement_score": np.round(np.random.uniform(0, 1, n), 3),
        "sentiment_score": np.round(np.random.uniform(-1, 1, n), 3),  # -1 negative .. 1 positive
    })
    return df

def generate_transactions(n=N_CUSTOMERS):
    categories = ["Electronics", "Beauty", "Fashion", "Home & Garden", "Sports", "Books"]
    payment_methods = ["Credit Card", "Debit Card", "PayPal", "Mobile Money"]
    rows = []
    txn_id = 1
    for cust_id in range(1, n + 1):
        n_txns = np.random.randint(1, 6)
        for _ in range(n_txns):
            rows.append({
                "transaction_id": txn_id,
                "customer_id": cust_id,
                "purchase_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.random.randint(0, 500), unit="D"),
                "product_category": np.random.choice(categories),
                "purchase_amount": np.round(np.random.uniform(5, 500), 2),
                "payment_method": np.random.choice(payment_methods),
                "review_score": np.random.randint(1, 6),
            })
            txn_id += 1
    return pd.DataFrame(rows)

if __name__ == "__main__":
    social_path = RAW_DIR / "customer_social_profiles.csv"
    txn_path = RAW_DIR / "customer_transactions.csv"

    if not social_path.exists():
        generate_social_profiles().to_csv(social_path, index=False)
        print(f"[placeholder] wrote {social_path}")
    else:
        print(f"[skip] {social_path} already exists (using your real data)")

    if not txn_path.exists():
        generate_transactions().to_csv(txn_path, index=False)
        print(f"[placeholder] wrote {txn_path}")
    else:
        print(f"[skip] {txn_path} already exists (using your real data)")
