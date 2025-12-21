#!/usr/bin/env python
"""
🛍️ Fashion Recommendation MLOps Platform - Full Demo
=====================================================

This script demonstrates the complete ML pipeline for a fashion recommendation
and ranking system. It showcases:

1. Data Preparation - Download/prepare H&M transaction data
2. Feature Engineering - Build user and item features
3. Model Training - Train baseline and ranking models
4. API Serving - Start FastAPI recommendation service
5. Live Demo - Test the API with sample requests

Perfect for recruiters and interviewers to see the full system in action!

Usage:
    python scripts/run_full_demo.py

Author: Your Name
"""

import os
import sys
import time
import subprocess
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Rich console for beautiful output
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich import print as rprint
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Note: Install 'rich' for better output: pip install rich")

console = Console() if RICH_AVAILABLE else None


def print_header(title: str, subtitle: str = ""):
    """Print a styled header."""
    if RICH_AVAILABLE:
        console.print()
        console.print(Panel(f"[bold cyan]{title}[/bold cyan]\n{subtitle}", 
                           border_style="cyan"))
    else:
        print("\n" + "=" * 60)
        print(f"  {title}")
        if subtitle:
            print(f"  {subtitle}")
        print("=" * 60)


def print_success(msg: str):
    """Print success message."""
    if RICH_AVAILABLE:
        console.print(f"[green]✅ {msg}[/green]")
    else:
        print(f"✅ {msg}")


def print_info(msg: str):
    """Print info message."""
    if RICH_AVAILABLE:
        console.print(f"[blue]ℹ️  {msg}[/blue]")
    else:
        print(f"ℹ️  {msg}")


def print_error(msg: str):
    """Print error message."""
    if RICH_AVAILABLE:
        console.print(f"[red]❌ {msg}[/red]")
    else:
        print(f"❌ {msg}")


def run_command(cmd: list, description: str, cwd: str = None) -> bool:
    """Run a command and show progress."""
    print_info(f"Running: {description}")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd or str(project_root),
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode == 0:
            print_success(f"{description} - Complete!")
            return True
        else:
            print_error(f"{description} - Failed!")
            if result.stderr:
                print(f"Error: {result.stderr[:500]}")
            return False
    except subprocess.TimeoutExpired:
        print_error(f"{description} - Timeout!")
        return False
    except Exception as e:
        print_error(f"{description} - Error: {e}")
        return False


def check_prerequisites():
    """Check that all prerequisites are met."""
    print_header("🔍 Checking Prerequisites", "Verifying environment setup")
    
    checks = []
    
    # Check Python version
    import platform
    py_version = platform.python_version()
    checks.append(("Python Version", py_version, "3.11" in py_version or "3.12" in py_version or "3.13" in py_version))
    
    # Check required packages
    required = ["pandas", "numpy", "lightgbm", "fastapi", "loguru"]
    for pkg in required:
        try:
            __import__(pkg)
            checks.append((f"Package: {pkg}", "✓ Installed", True))
        except ImportError:
            checks.append((f"Package: {pkg}", "✗ Missing", False))
    
    # Check data directory
    data_dir = project_root / "data"
    checks.append(("Data Directory", str(data_dir), data_dir.exists()))
    
    # Check models directory  
    models_dir = project_root / "models"
    checks.append(("Models Directory", str(models_dir), models_dir.exists()))
    
    # Print results
    if RICH_AVAILABLE:
        table = Table(title="Prerequisites Check")
        table.add_column("Check", style="cyan")
        table.add_column("Status", style="white")
        table.add_column("Result", style="green")
        
        for name, status, passed in checks:
            result = "✅ Pass" if passed else "❌ Fail"
            table.add_row(name, status, result)
        
        console.print(table)
    else:
        for name, status, passed in checks:
            result = "✅ Pass" if passed else "❌ Fail"
            print(f"  {name}: {status} - {result}")
    
    all_passed = all(c[2] for c in checks)
    
    if all_passed:
        print_success("All prerequisites met!")
    else:
        print_error("Some prerequisites missing. Install required packages first.")
    
    return all_passed


def step_1_prepare_data():
    """Step 1: Download and prepare dataset."""
    print_header("📥 Step 1: Data Preparation", "Downloading H&M dataset and preparing interactions")
    
    # Check if data already exists
    features_dir = project_root / "data" / "features"
    if (features_dir / "user_features.parquet").exists():
        print_success("Data already prepared! Skipping download.")
        
        # Show data stats
        import pandas as pd
        users = pd.read_parquet(features_dir / "user_features.parquet")
        items = pd.read_parquet(features_dir / "item_features.parquet")
        
        if RICH_AVAILABLE:
            table = Table(title="Dataset Statistics")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="white")
            table.add_row("Users", f"{len(users):,}")
            table.add_row("Items", f"{len(items):,}")
            console.print(table)
        else:
            print(f"  Users: {len(users):,}")
            print(f"  Items: {len(items):,}")
        
        return True
    
    # Run data preparation
    python_exe = sys.executable
    
    success = run_command(
        [python_exe, "-m", "src.data.download_dataset"],
        "Download/Create Sample Dataset"
    )
    
    if success:
        success = run_command(
            [python_exe, "-m", "src.data.prepare_interactions"],
            "Prepare Interactions"
        )
    
    return success


def step_2_build_features():
    """Step 2: Build feature engineering."""
    print_header("🔧 Step 2: Feature Engineering", "Building user and item features for ML models")
    
    # Check if features already exist
    features_dir = project_root / "data" / "features"
    if (features_dir / "training_features.parquet").exists():
        print_success("Features already built!")
        
        import pandas as pd
        train_features = pd.read_parquet(features_dir / "training_features.parquet")
        print_info(f"Training samples: {len(train_features):,}")
        print_info(f"Features: {len(train_features.columns)} columns")
        
        return True
    
    python_exe = sys.executable
    return run_command(
        [python_exe, "-m", "src.features.build_features"],
        "Build Features"
    )


def step_3_train_models():
    """Step 3: Train ML models."""
    print_header("🤖 Step 3: Model Training", "Training baseline and ranking models")
    
    # Check if models already exist
    models_dir = project_root / "models"
    models_exist = (
        (models_dir / "popularity_model.pkl").exists() and
        (models_dir / "ranker_model.pkl").exists()
    )
    
    if models_exist:
        print_success("Models already trained!")
        
        # Show model info - need custom unpickler for __main__ references
        import pickle
        from src.models.train_baseline import PopularityRecommender, CooccurrenceRecommender
        
        class ModelUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "__main__":
                    if name == "PopularityRecommender":
                        return PopularityRecommender
                    elif name == "CooccurrenceRecommender":
                        return CooccurrenceRecommender
                return super().find_class(module, name)
        
        try:
            with open(models_dir / "popularity_model.pkl", "rb") as f:
                pop_model = ModelUnpickler(f).load()
            print_info(f"Popularity model: {len(getattr(pop_model, 'popular_items', []))} popular items")
        except Exception as e:
            print_info(f"Models saved (pickle details: {e})")
        
        return True
    
    python_exe = sys.executable
    
    success = run_command(
        [python_exe, "-m", "src.models.train_baseline"],
        "Train Baseline Models (Popularity + Co-occurrence)"
    )
    
    if success:
        success = run_command(
            [python_exe, "-m", "src.models.train_ranker"],
            "Train LightGBM Ranker"
        )
    
    return success


def step_4_start_api():
    """Step 4: Start API server."""
    print_header("🚀 Step 4: Start API Service", "Launching FastAPI recommendation service")
    
    import httpx
    
    # Check if API is already running
    try:
        response = httpx.get("http://localhost:8000/health", timeout=2)
        if response.status_code == 200:
            print_success("API already running!")
            return True
    except:
        pass
    
    print_info("Starting API server...")
    
    python_exe = sys.executable
    
    # Start uvicorn in background
    process = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=str(project_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    
    # Wait for API to be ready
    for i in range(30):
        time.sleep(1)
        try:
            response = httpx.get("http://localhost:8000/health", timeout=2)
            if response.status_code == 200:
                print_success("API started successfully!")
                return True
        except:
            pass
    
    print_error("Failed to start API")
    return False


def step_5_demo_api():
    """Step 5: Demo the API."""
    print_header("🎯 Step 5: Live API Demo", "Testing recommendation endpoints")
    
    import httpx
    import pandas as pd
    
    # Health check
    print_info("Checking API health...")
    response = httpx.get("http://localhost:8000/health")
    health = response.json()
    
    if RICH_AVAILABLE:
        table = Table(title="API Health Status")
        table.add_column("Component", style="cyan")
        table.add_column("Status", style="white")
        table.add_row("Status", health["status"])
        table.add_row("Models Loaded", "✅" if health["models_loaded"] else "❌")
        table.add_row("Features Available", "✅" if health["features_available"] else "❌")
        console.print(table)
    else:
        print(f"  Status: {health['status']}")
        print(f"  Models Loaded: {'✅' if health['models_loaded'] else '❌'}")
        print(f"  Features: {'✅' if health['features_available'] else '❌'}")
    
    # Get recommendations
    print_info("\nFetching recommendations for sample users...")
    
    try:
        features_dir = project_root / "data" / "features"
        users = pd.read_parquet(features_dir / "user_features.parquet")
        sample_users = users["customer_id"].sample(3).tolist()
    except:
        sample_users = ["customer_000001", "customer_000002", "customer_000003"]
    
    for user_id in sample_users:
        response = httpx.get(
            "http://localhost:8000/recommend",
            params={"customer_id": user_id, "n": 5}
        )
        
        if response.status_code == 200:
            result = response.json()
            
            if RICH_AVAILABLE:
                console.print(f"\n[bold]Recommendations for {user_id}[/bold] (Latency: {result['latency_ms']:.1f}ms)")
                table = Table()
                table.add_column("Rank", style="cyan", justify="center")
                table.add_column("Article ID", style="white")
                table.add_column("Score", style="green", justify="right")
                
                for rec in result["recommendations"]:
                    table.add_row(str(rec["rank"]), rec["article_id"], f"{rec['score']:.4f}")
                
                console.print(table)
            else:
                print(f"\n  Recommendations for {user_id} (Latency: {result['latency_ms']:.1f}ms)")
                for rec in result["recommendations"]:
                    print(f"    {rec['rank']}. {rec['article_id']} (score: {rec['score']:.4f})")
    
    # Performance test
    print_info("\nRunning quick performance test (10 requests)...")
    
    latencies = []
    for user_id in users["customer_id"].sample(10).tolist() if "users" in dir() else sample_users:
        start = time.time()
        response = httpx.get(
            "http://localhost:8000/recommend",
            params={"customer_id": user_id, "n": 10}
        )
        latencies.append((time.time() - start) * 1000)
    
    if RICH_AVAILABLE:
        console.print("\n[bold]Performance Results[/bold]")
        table = Table()
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Avg Latency", f"{sum(latencies)/len(latencies):.1f}ms")
        table.add_row("Min Latency", f"{min(latencies):.1f}ms")
        table.add_row("Max Latency", f"{max(latencies):.1f}ms")
        table.add_row("Throughput", f"{len(latencies)/(sum(latencies)/1000):.1f} req/s")
        console.print(table)
    else:
        print(f"\n  Avg Latency: {sum(latencies)/len(latencies):.1f}ms")
        print(f"  Min Latency: {min(latencies):.1f}ms")
        print(f"  Max Latency: {max(latencies):.1f}ms")
        print(f"  Throughput: {len(latencies)/(sum(latencies)/1000):.1f} req/s")
    
    return True


def print_summary():
    """Print final summary."""
    print_header("🎉 Demo Complete!", "Fashion Recommendation MLOps Platform")
    
    summary = """
╔══════════════════════════════════════════════════════════════╗
║                    Skills Demonstrated                       ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  🔹 ML Engineering                                           ║
║     • Recommendation system design                           ║
║     • Collaborative filtering & ranking models               ║
║     • Feature engineering for personalization                ║
║     • Model evaluation with ranking metrics                  ║
║                                                              ║
║  🔹 Data Engineering                                         ║
║     • ETL pipeline implementation                            ║
║     • Parquet-based feature storage                          ║
║     • Negative sampling strategies                           ║
║                                                              ║
║  🔹 MLOps                                                    ║
║     • Docker-based infrastructure                            ║
║     • MLflow experiment tracking                             ║
║     • FastAPI model serving                                  ║
║     • Prometheus + Grafana monitoring                        ║
║     • Feature store integration (Feast)                      ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║                      Access Points                           ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  📊 API Docs:       http://localhost:8000/docs               ║
║  📈 Prometheus:     http://localhost:9090                    ║
║  📉 Grafana:        http://localhost:3000  (admin/admin)     ║
║  🔬 MLflow:         http://localhost:5000                    ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(summary)


def main():
    """Run the full demo."""
    start_time = time.time()
    
    if RICH_AVAILABLE:
        console.print("\n[bold magenta]🛍️  Fashion Recommendation MLOps Platform[/bold magenta]")
        console.print("[dim]Full Pipeline Demo[/dim]\n")
    else:
        print("\n🛍️  Fashion Recommendation MLOps Platform")
        print("Full Pipeline Demo\n")
    
    # Check prerequisites
    if not check_prerequisites():
        print_error("Please install missing prerequisites first.")
        return 1
    
    # Run pipeline steps
    steps = [
        ("Data Preparation", step_1_prepare_data),
        ("Feature Engineering", step_2_build_features),
        ("Model Training", step_3_train_models),
        ("Start API", step_4_start_api),
        ("Live Demo", step_5_demo_api),
    ]
    
    for name, func in steps:
        try:
            if not func():
                print_error(f"Step failed: {name}")
                return 1
        except Exception as e:
            print_error(f"Error in {name}: {e}")
            return 1
    
    # Print summary
    elapsed = time.time() - start_time
    print_summary()
    
    print_info(f"Total time: {elapsed:.1f} seconds")
    print_success("Demo completed successfully! 🎉")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
