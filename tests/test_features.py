"""
Unit tests for feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.build_features import build_user_features, build_item_features


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    
    n_users = 50
    n_items = 100
    n_interactions = 500
    
    # Interactions
    end_date = datetime.now()
    interactions = pd.DataFrame({
        "customer_id": np.random.choice([f"user_{i}" for i in range(n_users)], n_interactions),
        "article_id": np.random.choice([f"item_{i}" for i in range(n_items)], n_interactions),
        "timestamp": [
            int((end_date - timedelta(days=np.random.randint(0, 365))).timestamp())
            for _ in range(n_interactions)
        ],
        "price": np.random.uniform(10, 200, n_interactions),
        "label": 1,
    })
    
    # Customers
    customers = pd.DataFrame({
        "customer_id": [f"user_{i}" for i in range(n_users)],
        "age": np.random.randint(18, 70, n_users),
        "club_member_status": np.random.choice(["ACTIVE", "PRE-CREATE"], n_users),
    })
    
    # Articles
    articles = pd.DataFrame({
        "article_id": [f"item_{i}" for i in range(n_items)],
        "product_type_name": np.random.choice(["Tops", "Bottoms", "Dresses"], n_items),
        "colour_group_name": np.random.choice(["Black", "White", "Blue"], n_items),
        "department_name": np.random.choice(["Ladieswear", "Menswear"], n_items),
        "product_group_name": np.random.choice(["Upper", "Lower"], n_items),
        "section_name": np.random.choice(["Casual", "Formal"], n_items),
    })
    
    return interactions, customers, articles


class TestUserFeatures:
    """Tests for user feature engineering."""
    
    def test_build_user_features(self, sample_data):
        """Test building user features."""
        interactions, customers, articles = sample_data
        
        user_features = build_user_features(interactions, customers, articles)
        
        assert "customer_id" in user_features.columns
        assert "purchase_count" in user_features.columns
        assert "favorite_category" in user_features.columns
        assert "event_timestamp" in user_features.columns
        
        # Check no null IDs
        assert not user_features["customer_id"].isna().any()
        
        # Check purchase count is positive
        assert (user_features["purchase_count"] > 0).all()
    
    def test_user_features_all_users(self, sample_data):
        """Test that all users with interactions get features."""
        interactions, customers, articles = sample_data
        
        user_features = build_user_features(interactions, customers, articles)
        
        interaction_users = set(interactions["customer_id"].unique())
        feature_users = set(user_features["customer_id"].unique())
        
        assert interaction_users == feature_users


class TestItemFeatures:
    """Tests for item feature engineering."""
    
    def test_build_item_features(self, sample_data):
        """Test building item features."""
        interactions, customers, articles = sample_data
        
        item_features = build_item_features(interactions, articles)
        
        assert "article_id" in item_features.columns
        assert "total_purchases" in item_features.columns
        assert "popularity_score" in item_features.columns
        assert "product_type_name" in item_features.columns
        
        # Check no null IDs
        assert not item_features["article_id"].isna().any()
        
        # Check popularity score is non-negative
        assert (item_features["popularity_score"] >= 0).all()
    
    def test_item_features_all_items(self, sample_data):
        """Test that all items with interactions get features."""
        interactions, customers, articles = sample_data
        
        item_features = build_item_features(interactions, articles)
        
        interaction_items = set(interactions["article_id"].unique())
        feature_items = set(item_features["article_id"].unique())
        
        assert interaction_items == feature_items
