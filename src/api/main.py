"""
FastAPI Recommendation Service.

This module provides REST API endpoints for the recommendation system:
- /health: Health check
- /recommend: Get personalized recommendations
- /rank: Rerank candidate items
- /metrics: Prometheus metrics

Usage:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import time
import pickle
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from loguru import logger
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


# =============================================================================
# Prometheus Metrics
# =============================================================================

REQUEST_COUNT = Counter(
    "recommendation_requests_total",
    "Total number of recommendation requests",
    ["endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "recommendation_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)

FEATURE_FETCH_LATENCY = Histogram(
    "feature_fetch_latency_seconds",
    "Feature fetch latency in seconds",
    ["feature_type"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25]
)

MODEL_INFERENCE_LATENCY = Histogram(
    "model_inference_latency_seconds",
    "Model inference latency in seconds",
    ["model_type"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25]
)

ACTIVE_REQUESTS = Gauge(
    "recommendation_active_requests",
    "Number of active requests"
)


# =============================================================================
# Request/Response Models
# =============================================================================

class RecommendationItem(BaseModel):
    """A single recommendation."""
    article_id: str
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    """Response for /recommend endpoint."""
    customer_id: str
    recommendations: List[RecommendationItem]
    model_version: str = "v1"
    latency_ms: float


class RankRequest(BaseModel):
    """Request for /rank endpoint."""
    customer_id: str
    candidate_ids: List[str] = Field(..., min_length=1, max_length=500)


class RankResponse(BaseModel):
    """Response for /rank endpoint."""
    customer_id: str
    ranked_items: List[RecommendationItem]
    latency_ms: float


class HealthResponse(BaseModel):
    """Response for /health endpoint."""
    status: str
    models_loaded: bool
    features_available: bool


# =============================================================================
# Model Manager
# =============================================================================

class ModelManager:
    """Manages loaded models and features."""
    
    def __init__(self):
        self.popularity_model = None
        self.cooccurrence_model = None
        self.ranker_model = None
        self.user_features = None
        self.item_features = None
        self.user_history = None
        self.is_loaded = False
    
    def load_models(self) -> None:
        """Load all models and feature data."""
        logger.info("Loading models and features...")
        
        models_dir = config.paths.models_dir
        features_dir = config.paths.features_dir
        
        # Import model classes before unpickling (required for pickle to find them)
        from src.models.train_baseline import PopularityRecommender, CooccurrenceRecommender
        
        # Custom unpickler to handle __main__ module references
        import io
        class ModelUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Redirect __main__ references to the actual module
                if module == "__main__":
                    if name == "PopularityRecommender":
                        return PopularityRecommender
                    elif name == "CooccurrenceRecommender":
                        return CooccurrenceRecommender
                return super().find_class(module, name)
        
        # Load baseline models
        try:
            with open(models_dir / "popularity_model.pkl", "rb") as f:
                self.popularity_model = ModelUnpickler(f).load()
            logger.info("Loaded popularity model")
        except FileNotFoundError:
            logger.warning("Popularity model not found")
        except Exception as e:
            logger.warning(f"Could not load popularity model: {e}")
        
        try:
            with open(models_dir / "cooccurrence_model.pkl", "rb") as f:
                self.cooccurrence_model = ModelUnpickler(f).load()
            logger.info("Loaded co-occurrence model")
        except FileNotFoundError:
            logger.warning("Co-occurrence model not found")
        except Exception as e:
            logger.warning(f"Could not load co-occurrence model: {e}")
        
        # Load ranker model
        try:
            from src.models.train_ranker import LightGBMRanker
            self.ranker_model = LightGBMRanker.load(models_dir / "ranker_model.pkl")
            logger.info("Loaded ranker model")
        except FileNotFoundError:
            logger.warning("Ranker model not found")
        except Exception as e:
            logger.warning(f"Could not load ranker model: {e}")
        
        # Load features
        try:
            self.user_features = pd.read_parquet(features_dir / "user_features.parquet")
            self.item_features = pd.read_parquet(features_dir / "item_features.parquet")
            logger.info(f"Loaded features: {len(self.user_features)} users, {len(self.item_features)} items")
        except FileNotFoundError:
            logger.warning("Features not found")
        
        # Build user history lookup
        if self.user_features is not None:
            try:
                interactions = pd.read_parquet(config.paths.processed_dir / "train.parquet")
                interactions = interactions[interactions["label"] == 1]
                self.user_history = (
                    interactions
                    .groupby("customer_id")["article_id"]
                    .apply(list)
                    .to_dict()
                )
                logger.info(f"Built user history for {len(self.user_history)} users")
            except FileNotFoundError:
                logger.warning("Could not build user history")
                self.user_history = {}
        
        self.is_loaded = True
        logger.success("Model loading complete!")
    
    def get_user_features(self, customer_id: str) -> Optional[pd.DataFrame]:
        """Get features for a user."""
        if self.user_features is None:
            return None
        
        user_row = self.user_features[self.user_features["customer_id"] == customer_id]
        return user_row if len(user_row) > 0 else None
    
    def get_item_features(self, article_ids: List[str]) -> Optional[pd.DataFrame]:
        """Get features for items."""
        if self.item_features is None:
            return None
        
        item_rows = self.item_features[self.item_features["article_id"].isin(article_ids)]
        return item_rows if len(item_rows) > 0 else None
    
    def get_user_history(self, customer_id: str) -> List[str]:
        """Get purchase history for a user."""
        if self.user_history is None:
            return []
        return self.user_history.get(customer_id, [])


# Global model manager
model_manager = ModelManager()


# =============================================================================
# FastAPI Application
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting recommendation service...")
    model_manager.load_models()
    yield
    # Shutdown
    logger.info("Shutting down recommendation service...")


app = FastAPI(
    title="Fashion Recommendation API",
    description="ML-powered fashion recommendation service with personalized recommendations and ranking",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model_manager.is_loaded else "loading",
        models_loaded=model_manager.popularity_model is not None,
        features_available=model_manager.user_features is not None,
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/recommend", response_model=RecommendationResponse)
async def get_recommendations(
    customer_id: str = Query(..., description="Customer ID"),
    n: int = Query(10, ge=1, le=100, description="Number of recommendations"),
    use_ranker: bool = Query(True, description="Use ranking model for reranking"),
):
    """
    Get personalized recommendations for a customer.
    
    The recommendation pipeline:
    1. Generate candidates using popularity/co-occurrence
    2. Fetch user and item features
    3. Rerank candidates using LightGBM ranker
    4. Return top-N recommendations
    """
    start_time = time.time()
    ACTIVE_REQUESTS.inc()
    
    try:
        # Get user history
        user_history = model_manager.get_user_history(customer_id)
        exclude_items = set(user_history)
        
        # Step 1: Generate candidates
        with FEATURE_FETCH_LATENCY.labels(feature_type="candidates").time():
            if model_manager.cooccurrence_model is not None and user_history:
                candidates = model_manager.cooccurrence_model.get_candidates(
                    user_history,
                    n=config.model.n_candidates
                )
            elif model_manager.popularity_model is not None:
                candidates = model_manager.popularity_model.get_candidates(
                    n=config.model.n_candidates
                )
            else:
                raise HTTPException(
                    status_code=503,
                    detail="No recommendation model available"
                )
        
        # Filter out already purchased items
        candidates = [c for c in candidates if c not in exclude_items]
        
        if not candidates:
            REQUEST_COUNT.labels(endpoint="recommend", status="empty").inc()
            return RecommendationResponse(
                customer_id=customer_id,
                recommendations=[],
                latency_ms=(time.time() - start_time) * 1000,
            )
        
        # Step 2: Fetch features
        recommendations = []
        
        if use_ranker and model_manager.ranker_model is not None:
            with FEATURE_FETCH_LATENCY.labels(feature_type="user").time():
                user_features = model_manager.get_user_features(customer_id)
            
            with FEATURE_FETCH_LATENCY.labels(feature_type="item").time():
                item_features = model_manager.get_item_features(candidates)
            
            if user_features is not None and item_features is not None and len(item_features) > 0:
                # Create feature matrix for ranking
                user_row = user_features.iloc[0].to_dict()
                
                ranking_df = item_features.copy()
                for col, val in user_row.items():
                    if col not in ["customer_id", "event_timestamp"]:
                        ranking_df[col] = val
                ranking_df["customer_id"] = customer_id
                
                # Step 3: Rerank with model
                with MODEL_INFERENCE_LATENCY.labels(model_type="ranker").time():
                    ranked_items = model_manager.ranker_model.rank(ranking_df, n=n)
                
                for rank, (article_id, score) in enumerate(ranked_items, 1):
                    recommendations.append(RecommendationItem(
                        article_id=article_id,
                        score=float(score),
                        rank=rank,
                    ))
        
        # Fallback to baseline if ranker not used or failed
        if not recommendations:
            with MODEL_INFERENCE_LATENCY.labels(model_type="baseline").time():
                if model_manager.cooccurrence_model is not None and user_history:
                    recs = model_manager.cooccurrence_model.recommend(
                        customer_id,
                        user_history,
                        n=n,
                        exclude_items=exclude_items,
                    )
                else:
                    recs = model_manager.popularity_model.recommend(
                        customer_id,
                        n=n,
                        exclude_items=exclude_items,
                    )
                
                for rank, (article_id, score) in enumerate(recs, 1):
                    recommendations.append(RecommendationItem(
                        article_id=article_id,
                        score=float(score),
                        rank=rank,
                    ))
        
        latency_ms = (time.time() - start_time) * 1000
        REQUEST_COUNT.labels(endpoint="recommend", status="success").inc()
        REQUEST_LATENCY.labels(endpoint="recommend").observe(latency_ms / 1000)
        
        return RecommendationResponse(
            customer_id=customer_id,
            recommendations=recommendations,
            latency_ms=latency_ms,
        )
    
    except HTTPException:
        raise
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="recommend", status="error").inc()
        logger.error(f"Error generating recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()


@app.post("/rank", response_model=RankResponse)
async def rank_candidates(request: RankRequest):
    """
    Rerank candidate items for a customer.
    
    Use this endpoint when you have your own candidate generation
    and want to use the ranking model for reordering.
    """
    start_time = time.time()
    ACTIVE_REQUESTS.inc()
    
    try:
        customer_id = request.customer_id
        candidate_ids = request.candidate_ids
        
        if model_manager.ranker_model is None:
            raise HTTPException(
                status_code=503,
                detail="Ranking model not available"
            )
        
        # Fetch features
        with FEATURE_FETCH_LATENCY.labels(feature_type="user").time():
            user_features = model_manager.get_user_features(customer_id)
        
        with FEATURE_FETCH_LATENCY.labels(feature_type="item").time():
            item_features = model_manager.get_item_features(candidate_ids)
        
        if user_features is None or item_features is None or len(item_features) == 0:
            raise HTTPException(
                status_code=404,
                detail="Features not found for user or items"
            )
        
        # Create feature matrix
        user_row = user_features.iloc[0].to_dict()
        
        ranking_df = item_features.copy()
        for col, val in user_row.items():
            if col not in ["customer_id", "event_timestamp"]:
                ranking_df[col] = val
        ranking_df["customer_id"] = customer_id
        
        # Rank
        with MODEL_INFERENCE_LATENCY.labels(model_type="ranker").time():
            ranked_items = model_manager.ranker_model.rank(
                ranking_df,
                n=len(candidate_ids)
            )
        
        recommendations = []
        for rank, (article_id, score) in enumerate(ranked_items, 1):
            recommendations.append(RecommendationItem(
                article_id=article_id,
                score=float(score),
                rank=rank,
            ))
        
        latency_ms = (time.time() - start_time) * 1000
        REQUEST_COUNT.labels(endpoint="rank", status="success").inc()
        REQUEST_LATENCY.labels(endpoint="rank").observe(latency_ms / 1000)
        
        return RankResponse(
            customer_id=customer_id,
            ranked_items=recommendations,
            latency_ms=latency_ms,
        )
    
    except HTTPException:
        raise
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="rank", status="error").inc()
        logger.error(f"Error ranking items: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Fashion Recommendation API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/recommend": "Get personalized recommendations",
            "/rank": "Rerank candidate items",
            "/metrics": "Prometheus metrics",
            "/docs": "API documentation",
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
