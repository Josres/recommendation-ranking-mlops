"""
Feast Feature Store Configuration.

This file defines the feature repository for the Fashion Recommendation platform.
"""

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64, String


# =============================================================================
# Entities
# =============================================================================

customer = Entity(
    name="customer",
    join_keys=["customer_id"],
    description="Customer/User entity for personalization",
)

article = Entity(
    name="article",
    join_keys=["article_id"],
    description="Article/Product entity",
)


# =============================================================================
# Data Sources
# =============================================================================

user_features_source = FileSource(
    name="user_features_source",
    path="data/features/user_features.parquet",
    timestamp_field="event_timestamp",
)

item_features_source = FileSource(
    name="item_features_source",
    path="data/features/item_features.parquet",
    timestamp_field="event_timestamp",
)


# =============================================================================
# Feature Views
# =============================================================================

user_features = FeatureView(
    name="user_features",
    entities=[customer],
    ttl=timedelta(days=1),
    schema=[
        Field(name="purchase_count", dtype=Int64),
        Field(name="avg_price", dtype=Float32),
        Field(name="unique_items", dtype=Int64),
        Field(name="days_since_last_purchase", dtype=Float32),
        Field(name="days_active", dtype=Float32),
        Field(name="purchase_frequency", dtype=Float32),
        Field(name="unique_categories", dtype=Int64),
        Field(name="favorite_category", dtype=String),
        Field(name="favorite_color", dtype=String),
        Field(name="age", dtype=Float32),
        Field(name="club_member_status", dtype=String),
    ],
    source=user_features_source,
    online=True,
    tags={"team": "ml-platform", "feature_group": "user"},
)

item_features = FeatureView(
    name="item_features",
    entities=[article],
    ttl=timedelta(days=1),
    schema=[
        Field(name="total_purchases", dtype=Int64),
        Field(name="unique_buyers", dtype=Int64),
        Field(name="avg_purchase_price", dtype=Float32),
        Field(name="days_since_first_purchase", dtype=Float32),
        Field(name="days_since_last_purchase", dtype=Float32),
        Field(name="purchases_7d", dtype=Int64),
        Field(name="purchase_trend_7d", dtype=Float32),
        Field(name="popularity_score", dtype=Float32),
        Field(name="product_type_name", dtype=String),
        Field(name="product_group_name", dtype=String),
        Field(name="colour_group_name", dtype=String),
        Field(name="department_name", dtype=String),
        Field(name="section_name", dtype=String),
    ],
    source=item_features_source,
    online=True,
    tags={"team": "ml-platform", "feature_group": "item"},
)
