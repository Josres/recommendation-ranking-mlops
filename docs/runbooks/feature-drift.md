# Feature Drift Runbook

## Overview
This runbook describes how to handle feature drift alerts in the recommendation system.

## Alert Trigger
- PSI > 0.2 for any feature
- Alert: `FeatureDriftDetected`

## What is Feature Drift?
Feature drift occurs when the statistical properties of features change over time, potentially degrading model performance. This can happen due to:
- Seasonal changes in user behavior
- New product categories
- Data pipeline issues
- External events (holidays, promotions)

## Diagnostic Steps

### 1. Run Drift Detection
```bash
make drift-check
```

### 2. Check Database for Historical Drift
```sql
-- Connect to PostgreSQL
SELECT 
    feature_name,
    timestamp,
    drift_detected,
    psi,
    ks_pvalue
FROM feature_drift_log
WHERE timestamp > NOW() - INTERVAL '7 days'
ORDER BY timestamp DESC;
```

### 3. Identify Drifted Features
Look at the drift report for:
- Which features have PSI > 0.2
- KS test p-values < 0.05
- New categories appearing
- Mean shifts > 2 standard deviations

### 4. Compare Distributions
```python
# In a notebook or script
import pandas as pd

# Load baseline and current features
baseline = pd.read_parquet("data/features/user_features_baseline.parquet")
current = pd.read_parquet("data/features/user_features.parquet")

# Compare distributions
for col in ['purchase_count', 'avg_price']:
    print(f"\n{col}:")
    print(f"  Baseline: mean={baseline[col].mean():.2f}, std={baseline[col].std():.2f}")
    print(f"  Current:  mean={current[col].mean():.2f}, std={current[col].std():.2f}")
```

## Common Causes and Solutions

### Seasonal Drift
**Symptoms**: Predictable patterns around holidays, seasons
**Solution**:
- Expected behavior - document and monitor
- Consider seasonal features
- Update baseline quarterly

### Data Quality Issues
**Symptoms**: Sudden, unexpected distribution changes
**Solution**:
1. Check data pipeline for errors
2. Validate upstream data sources
3. Check for missing data or nulls

### New Product Categories
**Symptoms**: New categorical values appearing
**Solution**:
1. Update feature encoders
2. Retrain model with new categories
3. Add handling for unknown categories

### User Behavior Change
**Symptoms**: Gradual shift in user metrics
**Solution**:
1. Monitor model performance (offline metrics)
2. Consider model retraining
3. Update feature engineering logic

## Remediation Actions

### Short-term (< 1 hour)
1. Document the drift in incident log
2. Check if model performance is impacted
3. If critical, fall back to popularity model

### Medium-term (< 1 day)
1. Investigate root cause
2. Fix data quality issues if any
3. Run A/B test with updated features

### Long-term (< 1 week)
1. Retrain model with recent data
2. Update baseline for drift detection
3. Review feature engineering logic
4. Update monitoring thresholds if needed

## Decision Tree

```
Drift Detected
    │
    ├── Is it expected (seasonal)?
    │   └── YES → Document and continue monitoring
    │
    ├── Is there a data quality issue?
    │   └── YES → Fix pipeline, regenerate features
    │
    ├── Has model performance degraded?
    │   ├── YES → Retrain model immediately
    │   └── NO → Schedule retraining
    │
    └── Are there new categories?
        └── YES → Update encoders, retrain model
```

## Escalation
- Page on-call ML engineer if:
  - Model accuracy drops > 10%
  - Multiple critical features drift simultaneously
  - Data pipeline appears broken

## Prevention
- Weekly drift monitoring reviews
- Automated retraining pipeline (future)
- Feature importance monitoring
- Regular baseline updates (monthly/quarterly)
