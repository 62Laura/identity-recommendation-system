"""
data_merge.py -- Task 1: Merge Tabular Data and Create a Prediction Dataset

Loads customer_social_profiles.csv and customer_transactions.csv from
data/raw/, merges them on customer_id, engineers features, and writes
data/merged_dataset.csv. The target column `product_category` is the
customer's MOST RECENT purchased category -- this is what the Product
Recommendation Model (Task 4) will learn to predict.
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
    return social, txns


def engineer_transaction_features(txns: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the transaction-level table to one row per customer."""
    txns = txns.sort_values("purchase_date")

    agg = txns.groupby("customer_id").agg(
        total_spent=("purchase_amount", "sum"),
        avg_purchase_amount=("purchase_amount", "mean"),
        num_transactions=("transaction_id", "count"),
        avg_review_score=("review_score", "mean"),
        favorite_payment_method=("payment_method", lambda x: x.mode().iat[0]),
    ).reset_index()

    # target = category of the customer's most recent purchase
    last_purchase = txns.groupby("customer_id").tail(1)[["customer_id", "product_category"]]
    last_purchase = last_purchase.rename(columns={"product_category": "target_product_category"})

    # how many distinct categories a customer has bought (loyalty/breadth signal)
    breadth = txns.groupby("customer_id")["product_category"].nunique().rename("category_breadth").reset_index()

    out = agg.merge(last_purchase, on="customer_id").merge(breadth, on="customer_id")
    return out


def merge_datasets():
    social, txns = load_data()
    txn_features = engineer_transaction_features(txns)

    merged = social.merge(txn_features, on="customer_id", how="inner")

    # a couple of cross-source engineered features
    merged["spend_per_follower"] = merged["total_spent"] / merged["followers"].replace(0, np.nan)
    merged["spend_per_follower"] = merged["spend_per_follower"].fillna(0)
    merged["engagement_x_sentiment"] = merged["engagement_score"] * merged["sentiment_score"]

    # one-hot encode categoricals for modeling later (keep a raw copy too)
    merged_encoded = pd.get_dummies(
        merged,
        columns=["social_media_platform", "favorite_payment_method"],
        prefix=["platform", "payment"],
    )

    merged_encoded.to_csv(OUT, index=False)
    print(f"Merged dataset written to {OUT}  shape={merged_encoded.shape}")
    print(merged_encoded.head())
    return merged_encoded


if __name__ == "__main__":
    merge_datasets()
