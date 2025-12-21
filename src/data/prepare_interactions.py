"""
Prepare interaction dataset from H&M transactions.

This module converts raw transaction data into a clean interaction format
suitable for recommendation model training, including negative sampling.

Usage:
    python -m src.data.prepare_interactions
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CSV files from data/raw directory."""
    logger.info("Loading raw data files...")
    
    transactions = pd.read_csv(
        config.paths.raw_dir / "transactions_train.csv",
        parse_dates=["t_dat"]
    )
    customers = pd.read_csv(config.paths.raw_dir / "customers.csv")
    articles = pd.read_csv(config.paths.raw_dir / "articles.csv")
    
    logger.info(f"Loaded {len(transactions):,} transactions")
    logger.info(f"Loaded {len(customers):,} customers")
    logger.info(f"Loaded {len(articles):,} articles")
    
    return transactions, customers, articles


def create_interaction_table(transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Convert transactions to interaction format.
    
    Creates a table with columns:
        - customer_id: User identifier
        - article_id: Item identifier
        - timestamp: Unix timestamp of interaction
        - event_type: Type of event (purchase)
        - event_strength: Weight of the event
    """
    logger.info("Creating interaction table...")
    
    interactions = transactions.copy()
    
    # Convert date to timestamp
    interactions["timestamp"] = interactions["t_dat"].astype("int64") // 10**9
    
    # Add event information
    interactions["event_type"] = "purchase"
    interactions["event_strength"] = 1.0
    
    # Aggregate multiple purchases of same item by same user on same day
    interactions = (
        interactions
        .groupby(["customer_id", "article_id", "timestamp", "event_type"])
        .agg({
            "event_strength": "sum",
            "price": "mean"
        })
        .reset_index()
    )
    
    logger.info(f"Created {len(interactions):,} unique interactions")
    
    return interactions


def create_negative_samples(
    interactions: pd.DataFrame,
    articles: pd.DataFrame,
    negative_ratio: int = 4,
    strategy: str = "weekly"
) -> pd.DataFrame:
    """
    Create negative samples for training ranking models.
    
    Args:
        interactions: Positive interaction dataframe
        articles: Articles dataframe
        negative_ratio: Number of negative samples per positive
        strategy: Sampling strategy ('weekly' or 'random')
    
    Returns:
        DataFrame with both positive and negative samples
    """
    logger.info(f"Creating negative samples with {strategy} strategy (ratio: {negative_ratio})...")
    
    all_article_ids = set(articles["article_id"].unique())
    
    if strategy == "weekly":
        # Negative samples: items not bought in the same week
        interactions_with_week = interactions.copy()
        
        # Convert timestamp back to datetime for week calculation
        interactions_with_week["date"] = pd.to_datetime(
            interactions_with_week["timestamp"], unit="s"
        )
        interactions_with_week["week"] = interactions_with_week["date"].dt.isocalendar().week
        interactions_with_week["year"] = interactions_with_week["date"].dt.year
        
        # Get items bought per user per week
        user_week_items = (
            interactions_with_week
            .groupby(["customer_id", "year", "week"])["article_id"]
            .apply(set)
            .reset_index()
        )
        user_week_items.columns = ["customer_id", "year", "week", "bought_items"]
        
        # Sample negative items
        negative_samples = []
        
        for _, row in tqdm(
            user_week_items.iterrows(),
            total=len(user_week_items),
            desc="Generating negatives"
        ):
            available_items = list(all_article_ids - row["bought_items"])
            
            if len(available_items) == 0:
                continue
            
            n_positives = len(row["bought_items"])
            n_negatives = min(n_positives * negative_ratio, len(available_items))
            
            sampled_negatives = np.random.choice(
                available_items,
                size=n_negatives,
                replace=False
            )
            
            for article_id in sampled_negatives:
                negative_samples.append({
                    "customer_id": row["customer_id"],
                    "article_id": article_id,
                    "timestamp": interactions_with_week[
                        (interactions_with_week["customer_id"] == row["customer_id"]) &
                        (interactions_with_week["year"] == row["year"]) &
                        (interactions_with_week["week"] == row["week"])
                    ]["timestamp"].iloc[0],
                    "event_type": "negative",
                    "event_strength": 0.0,
                })
        
        negatives_df = pd.DataFrame(negative_samples)
    else:
        # Random negative sampling
        negative_samples = []
        user_items = interactions.groupby("customer_id")["article_id"].apply(set).to_dict()
        
        for customer_id, bought_items in tqdm(user_items.items(), desc="Generating negatives"):
            available_items = list(all_article_ids - bought_items)
            
            if len(available_items) == 0:
                continue
            
            n_negatives = min(len(bought_items) * negative_ratio, len(available_items))
            
            sampled_negatives = np.random.choice(
                available_items,
                size=n_negatives,
                replace=False
            )
            
            # Use a random timestamp from user's interactions
            user_timestamps = interactions[
                interactions["customer_id"] == customer_id
            ]["timestamp"].values
            
            for article_id in sampled_negatives:
                negative_samples.append({
                    "customer_id": customer_id,
                    "article_id": article_id,
                    "timestamp": np.random.choice(user_timestamps),
                    "event_type": "negative",
                    "event_strength": 0.0,
                })
        
        negatives_df = pd.DataFrame(negative_samples)
    
    # Combine positive and negative samples
    interactions["label"] = 1
    if len(negatives_df) > 0:
        negatives_df["label"] = 0
        combined = pd.concat([interactions, negatives_df], ignore_index=True)
    else:
        combined = interactions
    
    # Shuffle
    combined = combined.sample(frac=1, random_state=config.model.random_state).reset_index(drop=True)
    
    logger.info(f"Total samples: {len(combined):,}")
    logger.info(f"  - Positive: {(combined['label'] == 1).sum():,}")
    logger.info(f"  - Negative: {(combined['label'] == 0).sum():,}")
    
    return combined


def create_train_test_split(
    interactions: pd.DataFrame,
    test_days: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create time-based train/test split.
    
    Args:
        interactions: All interactions
        test_days: Number of days to use for test set
    
    Returns:
        Tuple of (train_df, test_df)
    """
    logger.info(f"Creating train/test split (last {test_days} days for test)...")
    
    max_timestamp = interactions["timestamp"].max()
    split_timestamp = max_timestamp - (test_days * 24 * 60 * 60)
    
    train = interactions[interactions["timestamp"] <= split_timestamp].copy()
    test = interactions[interactions["timestamp"] > split_timestamp].copy()
    
    logger.info(f"Train set: {len(train):,} samples")
    logger.info(f"Test set: {len(test):,} samples")
    
    return train, test


def save_processed_data(
    interactions: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    customers: pd.DataFrame,
    articles: pd.DataFrame
) -> None:
    """Save processed data to Parquet files."""
    logger.info("Saving processed data...")
    
    output_dir = config.paths.processed_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as Parquet for fast loading
    interactions.to_parquet(output_dir / "interactions.parquet", index=False)
    train.to_parquet(output_dir / "train.parquet", index=False)
    test.to_parquet(output_dir / "test.parquet", index=False)
    customers.to_parquet(output_dir / "customers.parquet", index=False)
    articles.to_parquet(output_dir / "articles.parquet", index=False)
    
    logger.success(f"Data saved to {output_dir}")


def main():
    """Main entry point."""
    logger.info("Starting data preparation...")
    
    # Load raw data
    transactions, customers, articles = load_raw_data()
    
    # Create interaction table
    interactions = create_interaction_table(transactions)
    
    # Create negative samples
    interactions_with_negatives = create_negative_samples(
        interactions,
        articles,
        negative_ratio=4,
        strategy="random"  # Use random for faster processing
    )
    
    # Create train/test split
    train, test = create_train_test_split(interactions_with_negatives)
    
    # Save processed data
    save_processed_data(
        interactions_with_negatives,
        train,
        test,
        customers,
        articles
    )
    
    logger.success("Data preparation complete!")


if __name__ == "__main__":
    main()
