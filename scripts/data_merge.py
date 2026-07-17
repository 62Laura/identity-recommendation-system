"""
data_merge.py -- Task 1: Merge Tabular Data and Create a Prediction Dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
OUT = BASE / "data" / "merged_dataset.csv"


def load_data():
    social = pd.read_csv(RAW / "customer_social_profiles.csv")
    txns = pd.read_csv(RAW / "customer_transactions.csv", parse_dates=["purchase_date"])

    social.columns = social.columns.str.strip()
    txns.columns = txns.columns.str.strip()

    social["customer_id_new"] = (
        social["customer_id_new"].astype(str).str.extract(r"(\d+)").astype(int)
    )
    txns["customer_id_legacy"] = txns["customer_id_legacy"].astype(int)

    social = social.rename(columns={"customer_id_new": "customer_id"})
    txns = txns.rename(columns={"customer_id_legacy": "customer_id"})

    return social, txns


def engineer_transaction_features(txns: pd.DataFrame) -> pd.DataFrame:
    txns = txns.sort_values("purchase_date")

    agg = txns.groupby("customer_id").agg(
        total_spent=("purchase_amount", "sum"),
        avg_purchase_amount=("purchase_amount", "mean"),
        num_transactions=("transaction_id", "count"),
        avg_customer_rating=("customer_rating", "mean"),
    ).reset_index()

    last_purchase = txns.groupby("customer_id").tail(1)[["customer_id", "product_category"]]
    last_purchase = last_purchase.rename(columns={"product_category": "target_product_category"})

    breadth = txns.groupby("customer_id")["product_category"].nunique().rename("category_breadth").reset_index()

    out = agg.merge(last_purchase, on="customer_id").merge(breadth, on="customer_id")
    return out


def merge_datasets():
    social, txns = load_data()
    txn_features = engineer_transaction_features(txns)

    merged = social.merge(txn_features, on="customer_id", how="inner")

    merged["spend_per_engagement"] = merged["total_spent"] / merged["engagement_score"].replace(0, np.nan)
    merged["spend_per_engagement"] = merged["spend_per_engagement"].fillna(0)
    merged["engagement_x_sentiment"] = merged["engagement_score"] * merged["review_sentiment"]
    merged["interest_x_rating"] = merged["purchase_interest_score"] * merged["avg_customer_rating"]

    merged_encoded = pd.get_dummies(
        merged,
        columns=["social_media_platform"],
        prefix="platform",
    )

    merged_encoded.to_csv(OUT, index=False)
    print(f"Merged dataset written to {OUT}  shape={merged_encoded.shape}")
    print(merged_encoded.head())
    return merged_encoded


if __name__ == "__main__":
    merge_datasets()
