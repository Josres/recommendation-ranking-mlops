"""
Train Baseline Recommender Models.

This module trains and evaluates baseline recommendation models:
1. Popularity-based recommender
2. Item-to-Item co-occurrence (collaborative filtering)

All experiments are logged to MLflow.

Usage:
    python -m src.models.train_baseline
"""

import os
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm
import mlflow
import mlflow.pyfunc

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


class PopularityRecommender:
    """
    Popularity-based recommender.
    
    Recommends items based on global popularity (purchase count).
    Simple but effective baseline.
    """
    
    def __init__(self):
        self.popular_items: List[str] = []
        self.item_scores: Dict[str, float] = {}
    
    def fit(self, interactions: pd.DataFrame) -> "PopularityRecommender":
        """
        Fit the popularity model.
        
        Args:
            interactions: DataFrame with columns [customer_id, article_id, ...]
        """
        logger.info("Fitting popularity recommender...")
        
        # Count purchases per item
        item_counts = (
            interactions
            .groupby("article_id")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        
        # Store popular items and scores
        self.popular_items = item_counts["article_id"].tolist()
        max_count = item_counts["count"].max()
        self.item_scores = dict(zip(
            item_counts["article_id"],
            item_counts["count"] / max_count  # Normalize to [0, 1]
        ))
        
        logger.info(f"Fitted on {len(self.popular_items):,} items")
        
        return self
    
    def recommend(
        self,
        customer_id: str,
        n: int = 10,
        exclude_items: Set[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Generate recommendations.
        
        Args:
            customer_id: User ID (not used in popularity model)
            n: Number of recommendations
            exclude_items: Items to exclude (e.g., already purchased)
            
        Returns:
            List of (article_id, score) tuples
        """
        if exclude_items is None:
            exclude_items = set()
        
        recommendations = []
        for item in self.popular_items:
            if item not in exclude_items:
                recommendations.append((item, self.item_scores[item]))
                if len(recommendations) >= n:
                    break
        
        return recommendations
    
    def get_candidates(self, n: int = 100) -> List[str]:
        """Get top-N popular items as candidates for ranking."""
        return self.popular_items[:n]


class CooccurrenceRecommender:
    """
    Item-to-Item Co-occurrence Recommender.
    
    Recommends items that are frequently purchased together with
    items the user has already purchased.
    """
    
    def __init__(self, min_cooccurrence: int = 2):
        self.min_cooccurrence = min_cooccurrence
        self.item_cooccurrence: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.item_popularity: Dict[str, int] = {}
        self.popular_items: List[str] = []
    
    def fit(self, interactions: pd.DataFrame) -> "CooccurrenceRecommender":
        """
        Fit the co-occurrence model.
        
        Args:
            interactions: DataFrame with columns [customer_id, article_id, ...]
        """
        logger.info("Fitting co-occurrence recommender...")
        
        # Get items per user
        user_items = (
            interactions
            .groupby("customer_id")["article_id"]
            .apply(list)
            .to_dict()
        )
        
        # Build co-occurrence matrix
        for customer_id, items in tqdm(user_items.items(), desc="Building co-occurrence"):
            unique_items = list(set(items))
            for i, item1 in enumerate(unique_items):
                for item2 in unique_items[i+1:]:
                    self.item_cooccurrence[item1][item2] += 1
                    self.item_cooccurrence[item2][item1] += 1
        
        # Calculate item popularity for fallback
        item_counts = interactions.groupby("article_id").size()
        self.item_popularity = item_counts.to_dict()
        self.popular_items = item_counts.sort_values(ascending=False).index.tolist()
        
        # Filter low co-occurrence pairs
        filtered_cooccurrence = defaultdict(dict)
        for item1, related in self.item_cooccurrence.items():
            for item2, count in related.items():
                if count >= self.min_cooccurrence:
                    filtered_cooccurrence[item1][item2] = count
        
        self.item_cooccurrence = filtered_cooccurrence
        
        n_pairs = sum(len(v) for v in self.item_cooccurrence.values()) // 2
        logger.info(f"Built co-occurrence with {n_pairs:,} item pairs")
        
        return self
    
    def recommend(
        self,
        customer_id: str,
        user_history: List[str],
        n: int = 10,
        exclude_items: Set[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Generate recommendations based on user's purchase history.
        
        Args:
            customer_id: User ID
            user_history: List of items user has interacted with
            n: Number of recommendations
            exclude_items: Items to exclude
            
        Returns:
            List of (article_id, score) tuples
        """
        if exclude_items is None:
            exclude_items = set()
        
        # Aggregate scores from co-occurring items
        candidate_scores = defaultdict(float)
        
        for item in user_history:
            if item in self.item_cooccurrence:
                for related_item, cooccur_count in self.item_cooccurrence[item].items():
                    if related_item not in exclude_items and related_item not in user_history:
                        # Score = sum of co-occurrence counts
                        candidate_scores[related_item] += cooccur_count
        
        # If no candidates from co-occurrence, fall back to popularity
        if not candidate_scores:
            return self._fallback_recommend(n, exclude_items | set(user_history))
        
        # Normalize and sort
        max_score = max(candidate_scores.values())
        sorted_candidates = sorted(
            candidate_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]
        
        return [(item, score / max_score) for item, score in sorted_candidates]
    
    def _fallback_recommend(
        self,
        n: int,
        exclude_items: Set[str]
    ) -> List[Tuple[str, float]]:
        """Fallback to popularity when no co-occurrence data available."""
        recommendations = []
        max_pop = max(self.item_popularity.values()) if self.item_popularity else 1
        
        for item in self.popular_items:
            if item not in exclude_items:
                score = self.item_popularity[item] / max_pop
                recommendations.append((item, score))
                if len(recommendations) >= n:
                    break
        
        return recommendations
    
    def get_candidates(
        self,
        user_history: List[str],
        n: int = 100
    ) -> List[str]:
        """Get candidate items for ranking based on co-occurrence."""
        candidates = set()
        
        for item in user_history:
            if item in self.item_cooccurrence:
                for related_item in self.item_cooccurrence[item]:
                    candidates.add(related_item)
                    if len(candidates) >= n:
                        break
        
        # Fill with popular items if needed
        if len(candidates) < n:
            for item in self.popular_items:
                if item not in user_history:
                    candidates.add(item)
                    if len(candidates) >= n:
                        break
        
        return list(candidates)[:n]


def evaluate_recommender(
    recommender,
    test_data: pd.DataFrame,
    train_data: pd.DataFrame,
    k_values: List[int] = [5, 10, 20, 50]
) -> Dict[str, float]:
    """
    Evaluate recommender using standard metrics.
    
    Metrics:
        - Recall@K: Fraction of relevant items retrieved
        - Precision@K: Fraction of retrieved items that are relevant
        - NDCG@K: Normalized Discounted Cumulative Gain
        - MAP@K: Mean Average Precision
    """
    logger.info("Evaluating recommender...")
    
    # Get ground truth: items purchased in test period per user
    test_user_items = (
        test_data[test_data["label"] == 1]
        .groupby("customer_id")["article_id"]
        .apply(set)
        .to_dict()
    )
    
    # Get user history from training data
    train_user_items = (
        train_data[train_data["label"] == 1]
        .groupby("customer_id")["article_id"]
        .apply(list)
        .to_dict()
    )
    
    metrics = {f"recall@{k}": [] for k in k_values}
    metrics.update({f"precision@{k}": [] for k in k_values})
    metrics.update({f"ndcg@{k}": [] for k in k_values})
    
    # Evaluate on users who have both training history and test purchases
    eval_users = set(train_user_items.keys()) & set(test_user_items.keys())
    logger.info(f"Evaluating on {len(eval_users):,} users")
    
    for customer_id in tqdm(list(eval_users)[:1000], desc="Evaluating"):  # Sample for speed
        ground_truth = test_user_items[customer_id]
        user_history = train_user_items.get(customer_id, [])
        exclude = set(user_history)  # Exclude training items
        
        # Get recommendations (wrapper handles history internally)
        recs = recommender.recommend(
            customer_id,
            n=max(k_values),
            exclude_items=exclude
        )
        
        recommended_items = [item for item, _ in recs]
        
        for k in k_values:
            top_k = set(recommended_items[:k])
            
            # Recall@K
            if len(ground_truth) > 0:
                recall = len(top_k & ground_truth) / len(ground_truth)
                metrics[f"recall@{k}"].append(recall)
            
            # Precision@K
            precision = len(top_k & ground_truth) / k if k > 0 else 0
            metrics[f"precision@{k}"].append(precision)
            
            # NDCG@K
            dcg = 0
            for i, item in enumerate(recommended_items[:k]):
                if item in ground_truth:
                    dcg += 1 / np.log2(i + 2)
            
            idcg = sum(1 / np.log2(i + 2) for i in range(min(len(ground_truth), k)))
            ndcg = dcg / idcg if idcg > 0 else 0
            metrics[f"ndcg@{k}"].append(ndcg)
    
    # Average metrics
    avg_metrics = {name: np.mean(values) for name, values in metrics.items()}
    
    return avg_metrics


class MLflowModelWrapper(mlflow.pyfunc.PythonModel):
    """Wrapper for MLflow model logging."""
    
    def __init__(self, model):
        self.model = model
    
    def predict(self, context, model_input):
        if isinstance(model_input, pd.DataFrame):
            customer_ids = model_input["customer_id"].tolist()
        else:
            customer_ids = model_input
        
        results = []
        for customer_id in customer_ids:
            recs = self.model.recommend(customer_id, n=10)
            results.append([item for item, _ in recs])
        
        return results


def check_mlflow_available() -> bool:
    """Quick check if MLflow server is available."""
    import socket
    from urllib.parse import urlparse
    
    # Check if MLflow is explicitly disabled
    if os.environ.get("DISABLE_MLFLOW", "").lower() in ("1", "true", "yes"):
        return False
    
    # Parse the tracking URI to get host and port
    parsed = urlparse(config.mlflow.tracking_uri)
    host = parsed.hostname or "localhost"
    port = parsed.port or 5000
    
    # Quick socket connection test with 1 second timeout
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except Exception:
        return False


def setup_mlflow():
    """Configure MLflow connection."""
    # Quick availability check first
    if not check_mlflow_available():
        raise ConnectionError("MLflow server not available")
    
    # Set environment variables for MinIO/S3
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = config.mlflow.s3_endpoint_url
    os.environ["AWS_ACCESS_KEY_ID"] = config.mlflow.aws_access_key_id
    os.environ["AWS_SECRET_ACCESS_KEY"] = config.mlflow.aws_secret_access_key
    
    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    
    # Create or get experiment
    experiment = mlflow.get_experiment_by_name(config.mlflow.experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            config.mlflow.experiment_name,
            artifact_location=f"s3://mlflow-artifacts/{config.mlflow.experiment_name}"
        )
    else:
        experiment_id = experiment.experiment_id
    
    mlflow.set_experiment(config.mlflow.experiment_name)
    
    return experiment_id


def train_and_log_models():
    """Train baseline models and log to MLflow."""
    logger.info("=" * 60)
    logger.info("Training Baseline Recommenders")
    logger.info("=" * 60)
    
    # Load data
    train_data = pd.read_parquet(config.paths.processed_dir / "train.parquet")
    test_data = pd.read_parquet(config.paths.processed_dir / "test.parquet")
    
    # Filter to positive interactions for training
    train_positive = train_data[train_data["label"] == 1]
    
    logger.info(f"Training data: {len(train_positive):,} interactions")
    logger.info(f"Test data: {len(test_data):,} samples")
    
    # Setup MLflow
    try:
        setup_mlflow()
        use_mlflow = True
        logger.info("MLflow logging enabled")
    except ConnectionError:
        logger.info("MLflow server not running - training without experiment tracking")
        logger.info("  Tip: Run 'make up' to start Docker services, or set DISABLE_MLFLOW=1")
        use_mlflow = False
    except Exception as e:
        logger.warning(f"MLflow setup failed: {e}")
        use_mlflow = False
    
    # =========================================================================
    # Train Popularity Model
    # =========================================================================
    
    logger.info("\n📊 Training Popularity Recommender...")
    
    popularity_model = PopularityRecommender()
    popularity_model.fit(train_positive)
    
    # Evaluate
    pop_metrics = evaluate_recommender(
        popularity_model,
        test_data,
        train_data,
        k_values=config.model.k_values
    )
    
    logger.info("\nPopularity Model Metrics:")
    for metric, value in pop_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    if use_mlflow:
        with mlflow.start_run(run_name="popularity_baseline"):
            mlflow.log_params({
                "model_type": "popularity",
                "n_items": len(popularity_model.popular_items),
            })
            mlflow.log_metrics(pop_metrics)
            
            # Log model
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=MLflowModelWrapper(popularity_model),
                registered_model_name=f"{config.mlflow.model_name}-popularity",
            )
    
    # =========================================================================
    # Train Co-occurrence Model
    # =========================================================================
    
    logger.info("\n📊 Training Co-occurrence Recommender...")
    
    cooccur_model = CooccurrenceRecommender(min_cooccurrence=2)
    cooccur_model.fit(train_positive)
    
    # For co-occurrence, we need to pass user history
    # Create a wrapper for evaluation
    class CooccurWrapper:
        def __init__(self, model, train_data):
            self.model = model
            self.user_history = (
                train_data
                .groupby("customer_id")["article_id"]
                .apply(list)
                .to_dict()
            )
        
        def recommend(self, customer_id, n=10, exclude_items=None):
            history = self.user_history.get(customer_id, [])
            return self.model.recommend(customer_id, history, n, exclude_items)
    
    cooccur_wrapper = CooccurWrapper(cooccur_model, train_positive)
    
    cooccur_metrics = evaluate_recommender(
        cooccur_wrapper,
        test_data,
        train_data,
        k_values=config.model.k_values
    )
    
    logger.info("\nCo-occurrence Model Metrics:")
    for metric, value in cooccur_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    if use_mlflow:
        with mlflow.start_run(run_name="cooccurrence_baseline"):
            mlflow.log_params({
                "model_type": "cooccurrence",
                "min_cooccurrence": cooccur_model.min_cooccurrence,
                "n_item_pairs": sum(len(v) for v in cooccur_model.item_cooccurrence.values()) // 2,
            })
            mlflow.log_metrics(cooccur_metrics)
    
    # =========================================================================
    # Save models locally
    # =========================================================================
    
    import pickle
    
    models_dir = config.paths.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    
    with open(models_dir / "popularity_model.pkl", "wb") as f:
        pickle.dump(popularity_model, f)
    
    with open(models_dir / "cooccurrence_model.pkl", "wb") as f:
        pickle.dump(cooccur_model, f)
    
    logger.success(f"\nModels saved to {models_dir}")
    
    # =========================================================================
    # Summary
    # =========================================================================
    
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)
    
    logger.info("\nModel Comparison (Recall@10):")
    logger.info(f"  Popularity:    {pop_metrics['recall@10']:.4f}")
    logger.info(f"  Co-occurrence: {cooccur_metrics['recall@10']:.4f}")
    
    return popularity_model, cooccur_model


def main():
    """Main entry point."""
    train_and_log_models()


if __name__ == "__main__":
    main()
