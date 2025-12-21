"""
Build features for recommendation models.

This module creates user and item features from interaction data,
suitable for both offline training and online serving via Feast.

Features:
    User Features:
        - purchase_count: Total number of purchases
        - avg_price: Average purchase price
        - days_since_last_purchase: Recency indicator
        - unique_categories: Number of unique categories purchased
        - favorite_category: Most purchased category
        - favorite_color: Most purchased color
        
    Item Features:
        - total_purchases: Total purchase count
        - unique_buyers: Number of unique customers
        - avg_purchase_price: Average selling price
        - days_since_first_purchase: Item age
        - purchase_trend_7d: Recent purchase trend
        - category: Product category
        - color: Product color

Usage:
    python -m src.features.build_features
"""

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed data files."""
    logger.info("Loading processed data...")
    
    interactions = pd.read_parquet(config.paths.processed_dir / "interactions.parquet")
    customers = pd.read_parquet(config.paths.processed_dir / "customers.parquet")
    articles = pd.read_parquet(config.paths.processed_dir / "articles.parquet")
    
    # Filter to positive interactions only for feature building
    interactions = interactions[interactions["label"] == 1].copy()
    
    logger.info(f"Loaded {len(interactions):,} positive interactions")
    
    return interactions, customers, articles


def build_user_features(
    interactions: pd.DataFrame,
    customers: pd.DataFrame,
    articles: pd.DataFrame,
    reference_date: datetime = None
) -> pd.DataFrame:
    """
    Build user-level features.
    
    Args:
        interactions: Interaction dataframe
        customers: Customer dataframe
        articles: Articles dataframe with categories
        reference_date: Reference date for recency features
        
    Returns:
        DataFrame with user features
    """
    logger.info("Building user features...")
    
    if reference_date is None:
        reference_date = datetime.now()
    
    reference_timestamp = int(reference_date.timestamp())
    
    # Convert timestamp to datetime
    interactions["date"] = pd.to_datetime(interactions["timestamp"], unit="s")
    
    # Merge with article info for category features
    interactions_with_articles = interactions.merge(
        articles[["article_id", "product_type_name", "colour_group_name"]],
        on="article_id",
        how="left"
    )
    
    # Basic aggregations
    user_stats = interactions.groupby("customer_id").agg(
        purchase_count=("article_id", "count"),
        avg_price=("price", "mean") if "price" in interactions.columns else ("event_strength", "count"),
        unique_items=("article_id", "nunique"),
        last_purchase_timestamp=("timestamp", "max"),
        first_purchase_timestamp=("timestamp", "min"),
    ).reset_index()
    
    # Calculate recency
    user_stats["days_since_last_purchase"] = (
        (reference_timestamp - user_stats["last_purchase_timestamp"]) / (24 * 60 * 60)
    ).clip(lower=0)
    
    user_stats["days_active"] = (
        (user_stats["last_purchase_timestamp"] - user_stats["first_purchase_timestamp"]) / (24 * 60 * 60)
    ).clip(lower=1)
    
    user_stats["purchase_frequency"] = user_stats["purchase_count"] / user_stats["days_active"]
    
    # Category preferences
    category_counts = (
        interactions_with_articles
        .groupby(["customer_id", "product_type_name"])
        .size()
        .reset_index(name="count")
    )
    
    # Get favorite category per user
    favorite_category = (
        category_counts
        .sort_values("count", ascending=False)
        .drop_duplicates("customer_id")
        [["customer_id", "product_type_name"]]
    )
    favorite_category.columns = ["customer_id", "favorite_category"]
    
    # Get unique categories per user
    unique_categories = (
        category_counts
        .groupby("customer_id")["product_type_name"]
        .nunique()
        .reset_index()
    )
    unique_categories.columns = ["customer_id", "unique_categories"]
    
    # Color preferences
    color_counts = (
        interactions_with_articles
        .groupby(["customer_id", "colour_group_name"])
        .size()
        .reset_index(name="count")
    )
    
    favorite_color = (
        color_counts
        .sort_values("count", ascending=False)
        .drop_duplicates("customer_id")
        [["customer_id", "colour_group_name"]]
    )
    favorite_color.columns = ["customer_id", "favorite_color"]
    
    # Merge all user features
    user_features = user_stats.merge(favorite_category, on="customer_id", how="left")
    user_features = user_features.merge(unique_categories, on="customer_id", how="left")
    user_features = user_features.merge(favorite_color, on="customer_id", how="left")
    
    # Merge with customer demographics
    user_features = user_features.merge(
        customers[["customer_id", "age", "club_member_status"]],
        on="customer_id",
        how="left"
    )
    
    # Fill missing values
    user_features["favorite_category"] = user_features["favorite_category"].fillna("Unknown")
    user_features["favorite_color"] = user_features["favorite_color"].fillna("Unknown")
    user_features["age"] = user_features["age"].fillna(user_features["age"].median())
    user_features["club_member_status"] = user_features["club_member_status"].fillna("Unknown")
    
    # Add event timestamp for Feast
    user_features["event_timestamp"] = pd.Timestamp.now(tz="UTC")
    
    # Select and reorder columns
    feature_columns = [
        "customer_id",
        "purchase_count",
        "avg_price",
        "unique_items",
        "days_since_last_purchase",
        "days_active",
        "purchase_frequency",
        "unique_categories",
        "favorite_category",
        "favorite_color",
        "age",
        "club_member_status",
        "event_timestamp",
    ]
    
    user_features = user_features[feature_columns]
    
    logger.info(f"Built features for {len(user_features):,} users")
    
    return user_features


def build_item_features(
    interactions: pd.DataFrame,
    articles: pd.DataFrame,
    reference_date: datetime = None
) -> pd.DataFrame:
    """
    Build item-level features.
    
    Args:
        interactions: Interaction dataframe
        articles: Articles dataframe
        reference_date: Reference date for recency features
        
    Returns:
        DataFrame with item features
    """
    logger.info("Building item features...")
    
    if reference_date is None:
        reference_date = datetime.now()
    
    reference_timestamp = int(reference_date.timestamp())
    
    # Basic aggregations
    item_stats = interactions.groupby("article_id").agg(
        total_purchases=("customer_id", "count"),
        unique_buyers=("customer_id", "nunique"),
        avg_purchase_price=("price", "mean") if "price" in interactions.columns else ("event_strength", "mean"),
        first_purchase_timestamp=("timestamp", "min"),
        last_purchase_timestamp=("timestamp", "max"),
    ).reset_index()
    
    # Calculate item age and recency
    item_stats["days_since_first_purchase"] = (
        (reference_timestamp - item_stats["first_purchase_timestamp"]) / (24 * 60 * 60)
    ).clip(lower=0)
    
    item_stats["days_since_last_purchase"] = (
        (reference_timestamp - item_stats["last_purchase_timestamp"]) / (24 * 60 * 60)
    ).clip(lower=0)
    
    # Calculate purchase trend (last 7 days vs previous 7 days)
    seven_days_ago = reference_timestamp - (7 * 24 * 60 * 60)
    fourteen_days_ago = reference_timestamp - (14 * 24 * 60 * 60)
    
    recent_purchases = (
        interactions[interactions["timestamp"] > seven_days_ago]
        .groupby("article_id")
        .size()
        .reset_index(name="purchases_7d")
    )
    
    previous_purchases = (
        interactions[
            (interactions["timestamp"] > fourteen_days_ago) &
            (interactions["timestamp"] <= seven_days_ago)
        ]
        .groupby("article_id")
        .size()
        .reset_index(name="purchases_14d_7d")
    )
    
    item_stats = item_stats.merge(recent_purchases, on="article_id", how="left")
    item_stats = item_stats.merge(previous_purchases, on="article_id", how="left")
    
    item_stats["purchases_7d"] = item_stats["purchases_7d"].fillna(0)
    item_stats["purchases_14d_7d"] = item_stats["purchases_14d_7d"].fillna(0)
    
    # Trend: positive = growing, negative = declining
    item_stats["purchase_trend_7d"] = (
        item_stats["purchases_7d"] - item_stats["purchases_14d_7d"]
    )
    
    # Calculate popularity score (log-scaled)
    item_stats["popularity_score"] = np.log1p(item_stats["total_purchases"])
    
    # Merge with article metadata
    item_features = item_stats.merge(
        articles[[
            "article_id",
            "product_type_name",
            "product_group_name",
            "colour_group_name",
            "department_name",
            "section_name",
        ]],
        on="article_id",
        how="left"
    )
    
    # Fill missing values
    for col in ["product_type_name", "product_group_name", "colour_group_name", 
                "department_name", "section_name"]:
        item_features[col] = item_features[col].fillna("Unknown")
    
    # Add event timestamp for Feast
    item_features["event_timestamp"] = pd.Timestamp.now(tz="UTC")
    
    # Select and reorder columns
    feature_columns = [
        "article_id",
        "total_purchases",
        "unique_buyers",
        "avg_purchase_price",
        "days_since_first_purchase",
        "days_since_last_purchase",
        "purchases_7d",
        "purchase_trend_7d",
        "popularity_score",
        "product_type_name",
        "product_group_name",
        "colour_group_name",
        "department_name",
        "section_name",
        "event_timestamp",
    ]
    
    item_features = item_features[feature_columns]
    
    logger.info(f"Built features for {len(item_features):,} items")
    
    return item_features


def build_training_features(
    train_data: pd.DataFrame,
    user_features: pd.DataFrame,
    item_features: pd.DataFrame
) -> pd.DataFrame:
    """
    Build feature matrix for model training.
    
    Joins user and item features with training interactions.
    """
    logger.info("Building training feature matrix...")
    
    # Merge features
    training_features = train_data.merge(
        user_features.drop(columns=["event_timestamp"]),
        on="customer_id",
        how="left"
    )
    
    training_features = training_features.merge(
        item_features.drop(columns=["event_timestamp"]),
        on="article_id",
        how="left"
    )
    
    # Fill missing values for cold start users/items
    numeric_cols = training_features.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        training_features[col] = training_features[col].fillna(0)
    
    categorical_cols = training_features.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if col not in ["customer_id", "article_id", "event_type"]:
            training_features[col] = training_features[col].fillna("Unknown")
    
    logger.info(f"Training feature matrix shape: {training_features.shape}")
    
    return training_features


def save_features(
    user_features: pd.DataFrame,
    item_features: pd.DataFrame,
    training_features: pd.DataFrame = None
) -> None:
    """Save feature tables to Parquet files."""
    logger.info("Saving features...")
    
    output_dir = config.paths.features_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    user_features.to_parquet(output_dir / "user_features.parquet", index=False)
    item_features.to_parquet(output_dir / "item_features.parquet", index=False)
    
    if training_features is not None:
        training_features.to_parquet(output_dir / "training_features.parquet", index=False)
    
    logger.success(f"Features saved to {output_dir}")


def main():
    """Main entry point."""
    logger.info("Starting feature engineering...")
    
    # Load data
    interactions, customers, articles = load_data()
    
    # Build features
    user_features = build_user_features(interactions, customers, articles)
    item_features = build_item_features(interactions, articles)
    
    # Build training features
    train_data = pd.read_parquet(config.paths.processed_dir / "train.parquet")
    training_features = build_training_features(train_data, user_features, item_features)
    
    # Save features
    save_features(user_features, item_features, training_features)
    
    # Print feature statistics
    logger.info("\nUser Feature Statistics:")
    logger.info(user_features.describe().to_string())
    
    logger.info("\nItem Feature Statistics:")
    logger.info(item_features.describe().to_string())
    
    logger.success("Feature engineering complete!")


if __name__ == "__main__":
    main()
