"""
Unit tests for recommendation models.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.train_baseline import PopularityRecommender, CooccurrenceRecommender


@pytest.fixture
def sample_interactions():
    """Create sample interaction data for testing."""
    np.random.seed(42)
    
    n_users = 100
    n_items = 50
    n_interactions = 1000
    
    data = {
        "customer_id": np.random.choice([f"user_{i}" for i in range(n_users)], n_interactions),
        "article_id": np.random.choice([f"item_{i}" for i in range(n_items)], n_interactions),
        "timestamp": np.random.randint(1000000, 2000000, n_interactions),
        "label": 1,
    }
    
    return pd.DataFrame(data)


class TestPopularityRecommender:
    """Tests for PopularityRecommender."""
    
    def test_fit(self, sample_interactions):
        """Test fitting the model."""
        model = PopularityRecommender()
        model.fit(sample_interactions)
        
        assert len(model.popular_items) > 0
        assert len(model.item_scores) > 0
    
    def test_recommend(self, sample_interactions):
        """Test generating recommendations."""
        model = PopularityRecommender()
        model.fit(sample_interactions)
        
        recs = model.recommend("user_0", n=5)
        
        assert len(recs) == 5
        assert all(isinstance(r[0], str) for r in recs)
        assert all(0 <= r[1] <= 1 for r in recs)
    
    def test_recommend_with_exclusion(self, sample_interactions):
        """Test excluding items from recommendations."""
        model = PopularityRecommender()
        model.fit(sample_interactions)
        
        exclude = {"item_0", "item_1", "item_2"}
        recs = model.recommend("user_0", n=5, exclude_items=exclude)
        
        recommended_items = {r[0] for r in recs}
        assert len(recommended_items & exclude) == 0
    
    def test_get_candidates(self, sample_interactions):
        """Test candidate generation."""
        model = PopularityRecommender()
        model.fit(sample_interactions)
        
        candidates = model.get_candidates(n=20)
        
        assert len(candidates) == 20
        assert len(set(candidates)) == 20  # All unique


class TestCooccurrenceRecommender:
    """Tests for CooccurrenceRecommender."""
    
    def test_fit(self, sample_interactions):
        """Test fitting the model."""
        model = CooccurrenceRecommender(min_cooccurrence=1)
        model.fit(sample_interactions)
        
        assert len(model.item_cooccurrence) > 0
        assert len(model.popular_items) > 0
    
    def test_recommend_with_history(self, sample_interactions):
        """Test recommendations based on user history."""
        model = CooccurrenceRecommender(min_cooccurrence=1)
        model.fit(sample_interactions)
        
        user_history = ["item_0", "item_1"]
        recs = model.recommend("user_0", user_history, n=5)
        
        assert len(recs) <= 5
        assert all(isinstance(r[0], str) for r in recs)
    
    def test_recommend_empty_history(self, sample_interactions):
        """Test fallback when user has no history."""
        model = CooccurrenceRecommender(min_cooccurrence=1)
        model.fit(sample_interactions)
        
        recs = model.recommend("new_user", [], n=5)
        
        # Should fall back to popularity
        assert len(recs) == 5
    
    def test_get_candidates(self, sample_interactions):
        """Test candidate generation."""
        model = CooccurrenceRecommender(min_cooccurrence=1)
        model.fit(sample_interactions)
        
        user_history = ["item_0"]
        candidates = model.get_candidates(user_history, n=20)
        
        assert len(candidates) <= 20
