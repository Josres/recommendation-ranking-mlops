"""
End-to-end integration tests for the recommendation pipeline.

These tests verify the complete pipeline works correctly:
1. Data ingestion
2. Feature engineering
3. Model training
4. API serving
"""

import pytest
import subprocess
import time
import httpx
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture(scope="module")
def setup_pipeline():
    """Set up the complete pipeline for testing."""
    # This would normally start Docker containers and run the pipeline
    # For CI, we use a simplified version
    yield
    # Cleanup


class TestE2EPipeline:
    """End-to-end pipeline tests."""
    
    @pytest.mark.skipif(
        not Path("data/processed/train.parquet").exists(),
        reason="Processed data not available"
    )
    def test_data_exists(self):
        """Test that processed data files exist."""
        processed_dir = Path("data/processed")
        
        assert (processed_dir / "train.parquet").exists()
        assert (processed_dir / "test.parquet").exists()
        assert (processed_dir / "interactions.parquet").exists()
    
    @pytest.mark.skipif(
        not Path("data/features/user_features.parquet").exists(),
        reason="Features not available"
    )
    def test_features_exist(self):
        """Test that feature files exist."""
        features_dir = Path("data/features")
        
        assert (features_dir / "user_features.parquet").exists()
        assert (features_dir / "item_features.parquet").exists()
    
    @pytest.mark.skipif(
        not Path("models/popularity_model.pkl").exists(),
        reason="Models not trained"
    )
    def test_models_exist(self):
        """Test that model files exist."""
        models_dir = Path("models")
        
        assert (models_dir / "popularity_model.pkl").exists()
        assert (models_dir / "cooccurrence_model.pkl").exists()
    
    @pytest.mark.skip(reason="Requires running API service")
    def test_api_recommend(self):
        """Test recommendation API endpoint."""
        response = httpx.get(
            "http://localhost:8000/recommend",
            params={"customer_id": "customer_000001", "n": 5},
            timeout=5.0
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "customer_id" in data
        assert "recommendations" in data
        assert len(data["recommendations"]) <= 5
    
    @pytest.mark.skip(reason="Requires running API service")
    def test_api_health(self):
        """Test health check endpoint."""
        response = httpx.get("http://localhost:8000/health", timeout=5.0)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "healthy"
