# 🚀 Quick Demo Guide

This guide helps recruiters and reviewers quickly run the demo to see the platform in action.

---

## ⏱️ Time Required: ~5 minutes

---

## Prerequisites

- **Python 3.11+** installed
- **Git** installed
- (Optional) **Docker Desktop** for full stack demo

---

## Option 1: Python Demo (Fastest)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/fashion-reco-mlops-platform.git
cd fashion-reco-mlops-platform
```

### Step 2: Create Virtual Environment

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Demo! 🎉

```bash
python scripts/run_full_demo.py
```

This will:
1. ✅ Check prerequisites
2. ✅ Prepare sample data (creates if not exists)
3. ✅ Build user & item features
4. ✅ Train ML models (Popularity, Co-occurrence, LightGBM Ranker)
5. ✅ Start the FastAPI server
6. ✅ Run live API tests with sample users
7. ✅ Show performance metrics

### Step 5: Explore the API

Open in your browser:
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

Try making requests:
```bash
# Get recommendations for a user
curl "http://localhost:8000/recommend?customer_id=customer_000001&n=5"

# Check health
curl http://localhost:8000/health
```

---

## Option 2: Docker Compose (Full MLOps Stack)

### Step 1: Start All Services

```bash
docker compose up -d
```

### Step 2: Wait for Services (~30 seconds)

Check status:
```bash
docker compose ps
```

### Step 3: Access Services

| Service | URL | Credentials |
|---------|-----|-------------|
| **API Docs** | http://localhost:8000/docs | - |
| **MLflow UI** | http://localhost:5000 | - |
| **Grafana** | http://localhost:3000 | admin/admin |
| **Prometheus** | http://localhost:9090 | - |
| **MinIO Console** | http://localhost:9001 | minio_admin/minio_password |

### Step 4: Clean Up

```bash
docker compose down
```

---

## 🎯 What to Look For

### In the Demo Script Output

1. **Prerequisites Check** - Shows Python version and installed packages
2. **Data Stats** - Number of users and items in the dataset
3. **Model Training** - Training progress and metrics
4. **API Health** - Service health status
5. **Live Recommendations** - Real recommendations for sample users
6. **Performance Test** - Latency and throughput metrics

### In the API Documentation (http://localhost:8000/docs)

1. **Interactive API** - Try endpoints directly in browser
2. **Request/Response Models** - See data structures
3. **Health Endpoint** - Check service status

### In the Codebase

| File | What It Shows |
|------|---------------|
| `src/api/main.py` | FastAPI service with Prometheus metrics |
| `src/features/build_features.py` | Feature engineering pipeline |
| `src/models/train_ranker.py` | LightGBM ranking model |
| `docker-compose.yml` | Full MLOps infrastructure |
| `tests/` | Comprehensive test suite |

---

## 🔧 Troubleshooting

### "Port already in use"

```bash
# Find and kill the process
# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac:
lsof -i :8000
kill -9 <PID>
```

### "Module not found"

```bash
# Make sure you're in the virtual environment
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Reinstall dependencies
pip install -r requirements.txt
```

### Docker Issues

```bash
# Restart Docker Desktop
# Then:
docker compose down
docker compose up -d
```

---

## 📊 Sample Output

```
🛍️  Fashion Recommendation MLOps Platform
Full Pipeline Demo

═══════════════════════════════════════════════════════════
  🔍 Checking Prerequisites
═══════════════════════════════════════════════════════════

✅ All prerequisites met!

═══════════════════════════════════════════════════════════
  📥 Step 1: Data Preparation
═══════════════════════════════════════════════════════════

✅ Data already prepared!
  Users: 10,000
  Items: 5,000

═══════════════════════════════════════════════════════════
  🔧 Step 2: Feature Engineering
═══════════════════════════════════════════════════════════

✅ Features already built!
  Training samples: 500,000

═══════════════════════════════════════════════════════════
  🤖 Step 3: Model Training
═══════════════════════════════════════════════════════════

✅ Models already trained!

═══════════════════════════════════════════════════════════
  🚀 Step 4: Start API Service
═══════════════════════════════════════════════════════════

✅ API started successfully!

═══════════════════════════════════════════════════════════
  🎯 Step 5: Live API Demo
═══════════════════════════════════════════════════════════

Recommendations for customer_003421 (Latency: 12.3ms)
┌──────┬──────────────────┬─────────┐
│ Rank │ Article ID       │ Score   │
├──────┼──────────────────┼─────────┤
│ 1    │ article_000042   │ 0.9234  │
│ 2    │ article_000156   │ 0.8912  │
│ 3    │ article_000891   │ 0.8567  │
│ 4    │ article_000234   │ 0.8123  │
│ 5    │ article_000567   │ 0.7891  │
└──────┴──────────────────┴─────────┘

Performance Results:
  Avg Latency: 15.2ms
  Min Latency: 8.1ms
  Max Latency: 23.4ms
  Throughput: 65.8 req/s

═══════════════════════════════════════════════════════════
  🎉 Demo Complete!
═══════════════════════════════════════════════════════════

  📊 API Docs:       http://localhost:8000/docs
  📈 Prometheus:     http://localhost:9090
  📉 Grafana:        http://localhost:3000

✅ Demo completed successfully! 🎉
```

---

## 💡 Questions?

Feel free to open an issue or reach out!
