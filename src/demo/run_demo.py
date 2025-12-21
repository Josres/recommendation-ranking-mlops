"""
Demo Script for Fashion Recommendation API.

This script demonstrates the recommendation service capabilities
by making sample requests and displaying results.

Usage:
    python -m src.demo.run_demo
"""

import sys
import json
from pathlib import Path

import httpx
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


API_BASE_URL = "http://localhost:8000"


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_recommendations(response: dict):
    """Pretty print recommendations."""
    print(f"\n  Customer: {response['customer_id']}")
    print(f"  Latency: {response['latency_ms']:.2f}ms")
    print(f"\n  {'Rank':<6} {'Article ID':<20} {'Score':<10}")
    print("  " + "-" * 40)
    
    for rec in response['recommendations']:
        print(f"  {rec['rank']:<6} {rec['article_id']:<20} {rec['score']:.4f}")


def demo_health_check():
    """Check API health."""
    print_header("Health Check")
    
    try:
        response = httpx.get(f"{API_BASE_URL}/health")
        health = response.json()
        
        print(f"\n  Status: {health['status']}")
        print(f"  Models Loaded: {'✅' if health['models_loaded'] else '❌'}")
        print(f"  Features Available: {'✅' if health['features_available'] else '❌'}")
        
        return health['status'] == 'healthy'
    except httpx.ConnectError:
        print("\n  ❌ Could not connect to API. Is the service running?")
        print("     Run: make serve")
        return False


def demo_recommendations():
    """Demo the /recommend endpoint."""
    print_header("Get Recommendations")
    
    # Load some sample customer IDs
    try:
        users = pd.read_parquet(config.paths.features_dir / "user_features.parquet")
        sample_customers = users["customer_id"].sample(3).tolist()
    except FileNotFoundError:
        sample_customers = ["customer_000001", "customer_000002", "customer_000003"]
    
    for customer_id in sample_customers:
        try:
            response = httpx.get(
                f"{API_BASE_URL}/recommend",
                params={"customer_id": customer_id, "n": 5}
            )
            
            if response.status_code == 200:
                print_recommendations(response.json())
            else:
                print(f"\n  Error for {customer_id}: {response.status_code}")
                print(f"  {response.text}")
        except Exception as e:
            print(f"\n  Error: {e}")


def demo_ranking():
    """Demo the /rank endpoint."""
    print_header("Rerank Candidates")
    
    # Get sample items
    try:
        items = pd.read_parquet(config.paths.features_dir / "item_features.parquet")
        sample_items = items["article_id"].sample(10).tolist()
        
        users = pd.read_parquet(config.paths.features_dir / "user_features.parquet")
        customer_id = users["customer_id"].sample(1).iloc[0]
    except FileNotFoundError:
        sample_items = [f"article_{i:06d}" for i in range(10)]
        customer_id = "customer_000001"
    
    print(f"\n  Ranking {len(sample_items)} candidates for {customer_id}")
    
    try:
        response = httpx.post(
            f"{API_BASE_URL}/rank",
            json={
                "customer_id": customer_id,
                "candidate_ids": sample_items
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"  Latency: {result['latency_ms']:.2f}ms")
            print(f"\n  {'Rank':<6} {'Article ID':<20} {'Score':<10}")
            print("  " + "-" * 40)
            
            for item in result['ranked_items'][:5]:
                print(f"  {item['rank']:<6} {item['article_id']:<20} {item['score']:.4f}")
        else:
            print(f"  Error: {response.status_code}")
            print(f"  {response.text}")
    except Exception as e:
        print(f"  Error: {e}")


def demo_load_test():
    """Simple load test demonstration."""
    print_header("Load Test (10 requests)")
    
    import time
    
    try:
        users = pd.read_parquet(config.paths.features_dir / "user_features.parquet")
        sample_customers = users["customer_id"].sample(10).tolist()
    except FileNotFoundError:
        sample_customers = [f"customer_{i:06d}" for i in range(10)]
    
    latencies = []
    errors = 0
    
    start_time = time.time()
    
    for customer_id in sample_customers:
        try:
            response = httpx.get(
                f"{API_BASE_URL}/recommend",
                params={"customer_id": customer_id, "n": 10},
                timeout=5.0
            )
            
            if response.status_code == 200:
                result = response.json()
                latencies.append(result['latency_ms'])
            else:
                errors += 1
        except Exception:
            errors += 1
    
    total_time = time.time() - start_time
    
    if latencies:
        print(f"\n  Requests: {len(sample_customers)}")
        print(f"  Successful: {len(latencies)}")
        print(f"  Errors: {errors}")
        print(f"\n  Total Time: {total_time*1000:.2f}ms")
        print(f"  Avg Latency: {sum(latencies)/len(latencies):.2f}ms")
        print(f"  Min Latency: {min(latencies):.2f}ms")
        print(f"  Max Latency: {max(latencies):.2f}ms")
        print(f"\n  Throughput: {len(latencies)/total_time:.2f} req/s")


def demo_api_info():
    """Show API information."""
    print_header("API Information")
    
    try:
        response = httpx.get(f"{API_BASE_URL}/")
        info = response.json()
        
        print(f"\n  Name: {info['name']}")
        print(f"  Version: {info['version']}")
        print("\n  Endpoints:")
        for endpoint, description in info['endpoints'].items():
            print(f"    {endpoint:<15} - {description}")
    except Exception as e:
        print(f"\n  Error: {e}")


def main():
    """Run all demos."""
    print("\n" + "🛍️ " * 10)
    print("   Fashion Recommendation MLOps Demo")
    print("🛍️ " * 10)
    
    # Check health first
    if not demo_health_check():
        print("\n⚠️  API is not available. Please start the service first:")
        print("   make up && make serve")
        return
    
    # Run demos
    demo_api_info()
    demo_recommendations()
    demo_ranking()
    demo_load_test()
    
    print_header("Demo Complete!")
    print("\n  🎉 All demos completed successfully!")
    print("\n  Next steps:")
    print("    - View MLflow UI:  http://localhost:5000")
    print("    - View Grafana:    http://localhost:3000")
    print("    - API Docs:        http://localhost:8000/docs")
    print()


if __name__ == "__main__":
    main()
