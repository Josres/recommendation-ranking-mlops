# High Latency Runbook

## Overview
This runbook describes how to diagnose and resolve high latency issues in the recommendation service.

## Alert Trigger
- p95 latency > 500ms for 2 minutes
- Alert: `HighLatency`

## Symptoms
- Slow API responses
- Timeout errors in client applications
- Increased error rates

## Diagnostic Steps

### 1. Check Current Latency
```bash
# Query Prometheus for current latency
curl -s 'http://localhost:9090/api/v1/query?query=histogram_quantile(0.95,sum(rate(recommendation_request_latency_seconds_bucket[5m]))by(le))' | jq
```

### 2. Identify Bottleneck
Check which component is slow:

```bash
# Feature fetch latency
curl -s 'http://localhost:9090/api/v1/query?query=histogram_quantile(0.95,sum(rate(feature_fetch_latency_seconds_bucket[5m]))by(le,feature_type))' | jq

# Model inference latency
curl -s 'http://localhost:9090/api/v1/query?query=histogram_quantile(0.95,sum(rate(model_inference_latency_seconds_bucket[5m]))by(le,model_type))' | jq
```

### 3. Check Service Resources
```bash
# Check container stats
docker stats mlops-api mlops-redis

# Check API logs
docker logs mlops-api --tail 100
```

### 4. Check Redis (Feature Store)
```bash
# Connect to Redis
docker exec -it mlops-redis redis-cli

# Check memory usage
INFO memory

# Check slow log
SLOWLOG GET 10
```

## Common Causes and Solutions

### High Feature Fetch Latency
**Cause**: Redis overloaded or network issues
**Solution**:
1. Scale Redis if memory is high
2. Check network connectivity
3. Consider increasing Redis connection pool

### High Model Inference Latency
**Cause**: Model too complex or CPU contention
**Solution**:
1. Consider model optimization (fewer trees, lower depth)
2. Add more API replicas
3. Enable model caching

### Cold Start
**Cause**: First requests after deployment are slow
**Solution**:
1. Implement warm-up on startup
2. Pre-load models and features
3. Add readiness probe with delay

### Too Many Candidates
**Cause**: Processing too many candidates for reranking
**Solution**:
1. Reduce `n_candidates` in config
2. Implement candidate filtering
3. Use approximate nearest neighbors

## Escalation
If issue persists after 15 minutes:
1. Page on-call ML engineer
2. Consider falling back to popularity-only recommendations
3. Enable circuit breaker for ranking model

## Prevention
- Monitor latency trends weekly
- Set up budget alerts for compute resources
- Regular load testing before major releases
