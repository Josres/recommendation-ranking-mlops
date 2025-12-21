"""
Configuration settings for the Fashion Recommendation MLOps Platform.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PathConfig:
    """Path configuration for data and artifacts."""
    
    # Base paths - __file__ is src/config.py, so parent.parent is project root
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    data_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data")
    
    # Data subdirectories
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"
    
    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"
    
    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"
    
    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"
    
    def ensure_dirs(self) -> None:
        """Create all necessary directories."""
        for dir_path in [self.raw_dir, self.processed_dir, self.features_dir, self.models_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class MLflowConfig:
    """MLflow configuration."""
    
    tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    experiment_name: str = "fashion-recommendation"
    model_name: str = "fashion-ranker"
    
    # S3/MinIO configuration
    s3_endpoint_url: str = field(
        default_factory=lambda: os.getenv("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")
    )
    aws_access_key_id: str = field(
        default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID", "minio_admin")
    )
    aws_secret_access_key: str = field(
        default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY", "minio_password")
    )


@dataclass
class FeastConfig:
    """Feast feature store configuration."""
    
    repo_path: str = field(
        default_factory=lambda: os.getenv("FEAST_REPO_PATH", "feature_store")
    )
    redis_host: str = field(
        default_factory=lambda: os.getenv("REDIS_HOST", "localhost")
    )
    redis_port: int = field(
        default_factory=lambda: int(os.getenv("REDIS_PORT", "6379"))
    )


@dataclass
class DatabaseConfig:
    """Database configuration."""
    
    host: str = field(default_factory=lambda: os.getenv("POSTGRES_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("POSTGRES_PORT", "5432")))
    user: str = field(default_factory=lambda: os.getenv("POSTGRES_USER", "mlops"))
    password: str = field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", "mlops_password"))
    database: str = field(default_factory=lambda: os.getenv("POSTGRES_DB", "mlops"))
    
    @property
    def connection_string(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class ModelConfig:
    """Model training configuration."""
    
    # Train/test split
    test_size: float = 0.2
    validation_size: float = 0.1
    random_state: int = 42
    
    # Candidate generation
    n_candidates: int = 100
    min_interactions: int = 5
    
    # Ranking model
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 6
    
    # Evaluation
    k_values: list = field(default_factory=lambda: [5, 10, 20, 50])


@dataclass
class APIConfig:
    """API configuration."""
    
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Response settings
    default_n_recommendations: int = 10
    max_n_recommendations: int = 100
    
    # Timeouts
    feature_fetch_timeout: float = 1.0
    model_inference_timeout: float = 2.0


@dataclass
class Config:
    """Main configuration class."""
    
    paths: PathConfig = field(default_factory=PathConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    feast: FeastConfig = field(default_factory=FeastConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    api: APIConfig = field(default_factory=APIConfig)
    
    def __post_init__(self):
        self.paths.ensure_dirs()


# Global config instance
config = Config()
