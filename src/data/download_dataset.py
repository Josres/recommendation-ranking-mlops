"""
Download H&M Personalized Fashion Recommendations dataset from Kaggle.

Requirements:
    - Kaggle API credentials configured (~/.kaggle/kaggle.json)
    - kaggle package installed (pip install kaggle)

Usage:
    python -m src.data.download_dataset
"""

import os
import sys
import zipfile
from pathlib import Path

from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


def check_kaggle_credentials() -> bool:
    """Check if Kaggle API credentials are configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        logger.warning(
            "Kaggle credentials not found at ~/.kaggle/kaggle.json\n"
            "Please follow these steps:\n"
            "1. Go to https://www.kaggle.com/account\n"
            "2. Click 'Create New API Token' to download kaggle.json\n"
            "3. Place the file at ~/.kaggle/kaggle.json\n"
            "4. Run: chmod 600 ~/.kaggle/kaggle.json"
        )
        return False
    return True


def download_hm_dataset() -> None:
    """Download H&M dataset from Kaggle."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        logger.warning("Kaggle package not installed. Creating sample data instead...")
        create_sample_data()
        return
    
    if not check_kaggle_credentials():
        logger.info("Attempting to use existing data or sample data...")
        create_sample_data()
        return
    
    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()
    
    competition_name = "h-and-m-personalized-fashion-recommendations"
    download_path = config.paths.raw_dir
    
    logger.info(f"Downloading H&M dataset to {download_path}")
    
    # Download competition files
    try:
        api.competition_download_files(
            competition=competition_name,
            path=download_path,
            quiet=False
        )
        logger.success("Dataset downloaded successfully!")
        
        # Extract zip files
        for zip_file in download_path.glob("*.zip"):
            logger.info(f"Extracting {zip_file.name}...")
            with zipfile.ZipFile(zip_file, 'r') as zf:
                zf.extractall(download_path)
            zip_file.unlink()  # Remove zip after extraction
            
        logger.success("Dataset extraction complete!")
        
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.info("Creating sample data for development...")
        create_sample_data()


def create_sample_data() -> None:
    """Create sample data for development/testing when real data isn't available."""
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    
    logger.info("Creating sample dataset for development...")
    
    np.random.seed(42)
    
    # Sample customers
    n_customers = 10000
    customers = pd.DataFrame({
        "customer_id": [f"customer_{i:06d}" for i in range(n_customers)],
        "age": np.random.randint(18, 70, n_customers),
        "club_member_status": np.random.choice(["ACTIVE", "PRE-CREATE", "LEFT CLUB"], n_customers, p=[0.7, 0.2, 0.1]),
        "fashion_news_frequency": np.random.choice(["Regularly", "Monthly", "None"], n_customers),
        "postal_code": np.random.randint(10000, 99999, n_customers).astype(str),
    })
    
    # Sample articles (products)
    n_articles = 5000
    categories = ["Tops", "Bottoms", "Dresses", "Outerwear", "Accessories", "Shoes", "Sportswear"]
    colors = ["Black", "White", "Blue", "Red", "Green", "Pink", "Grey", "Brown", "Navy", "Beige"]
    
    articles = pd.DataFrame({
        "article_id": [f"article_{i:06d}" for i in range(n_articles)],
        "product_type_name": np.random.choice(categories, n_articles),
        "product_group_name": np.random.choice(["Garment Upper body", "Garment Lower body", "Garment Full body", "Accessories"], n_articles),
        "colour_group_name": np.random.choice(colors, n_articles),
        "perceived_colour_value_name": np.random.choice(["Dark", "Light", "Medium", "Bright"], n_articles),
        "department_name": np.random.choice(["Ladieswear", "Menswear", "Kids", "Sport"], n_articles, p=[0.4, 0.3, 0.2, 0.1]),
        "index_group_name": np.random.choice(["Ladieswear", "Menswear", "Baby/Children", "Sport"], n_articles),
        "section_name": np.random.choice(["Contemporary Casual", "Divided", "Modern Classic", "Young Fashion"], n_articles),
        "garment_group_name": np.random.choice(["Jersey Basic", "Knitwear", "Outdoor", "Denim"], n_articles),
    })
    
    # Sample transactions
    n_transactions = 100000
    end_date = datetime(2020, 9, 22)
    start_date = end_date - timedelta(days=365)
    
    transactions = pd.DataFrame({
        "t_dat": [start_date + timedelta(days=np.random.randint(0, 365)) for _ in range(n_transactions)],
        "customer_id": np.random.choice(customers["customer_id"].values, n_transactions),
        "article_id": np.random.choice(articles["article_id"].values, n_transactions),
        "price": np.random.uniform(5, 200, n_transactions).round(2),
        "sales_channel_id": np.random.choice([1, 2], n_transactions, p=[0.7, 0.3]),
    })
    
    # Sort by date
    transactions = transactions.sort_values("t_dat").reset_index(drop=True)
    
    # Save to CSV
    customers.to_csv(config.paths.raw_dir / "customers.csv", index=False)
    articles.to_csv(config.paths.raw_dir / "articles.csv", index=False)
    transactions.to_csv(config.paths.raw_dir / "transactions_train.csv", index=False)
    
    logger.success(f"Sample data created:")
    logger.info(f"  - {n_customers:,} customers")
    logger.info(f"  - {n_articles:,} articles")
    logger.info(f"  - {n_transactions:,} transactions")


def verify_dataset() -> bool:
    """Verify that all required files are present."""
    required_files = [
        "transactions_train.csv",
        "customers.csv",
        "articles.csv",
    ]
    
    missing_files = []
    for filename in required_files:
        filepath = config.paths.raw_dir / filename
        if not filepath.exists():
            missing_files.append(filename)
    
    if missing_files:
        logger.warning(f"Missing files: {missing_files}")
        return False
    
    logger.success("All required dataset files are present!")
    return True


def main():
    """Main entry point."""
    logger.info("Starting dataset download/verification...")
    
    # Ensure directories exist
    config.paths.ensure_dirs()
    
    # Check if data already exists
    if verify_dataset():
        logger.info("Dataset already exists. Skipping download.")
        return
    
    # Download or create sample data
    download_hm_dataset()
    
    # Verify download
    if not verify_dataset():
        logger.error("Dataset verification failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
