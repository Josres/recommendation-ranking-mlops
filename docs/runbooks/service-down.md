# Service Down Runbook

## Overview
This runbook describes how to recover the recommendation service when it becomes unavailable.

## Alert Trigger
- Service unreachable for 1 minute
- Alert: `ServiceDown`

## Symptoms
- `/health` endpoint not responding
- 5xx errors from load balancer
- Prometheus target down

## Immediate Actions

### 1. Check Service Status
```bash
# Check all containers
docker-compose ps

# Check API container specifically
docker ps -a | grep mlops-api

# Check container logs
docker logs mlops-api --tail 200
```

### 2. Quick Recovery Attempts
```bash
# Restart the API service
docker-compose restart api

# If that fails, rebuild and restart
docker-compose up -d --build api

# If all services are affected
docker-compose down
docker-compose up -d
```

### 3. Verify Recovery
```bash
# Check health endpoint
curl http://localhost:8000/health

# Check logs for startup
docker logs mlops-api --tail 50
```

## Common Causes and Solutions

### Out of Memory
**Symptoms**: Container killed (OOMKilled)
**Solution**:
1. Increase container memory limits
2. Optimize model/feature loading
3. Add memory monitoring

```bash
# Check if OOM killed
docker inspect mlops-api | grep OOMKilled
```

### Model Loading Failure
**Symptoms**: Startup fails with model not found
**Solution**:
1. Verify model files exist
2. Check file permissions
3. Rebuild models if corrupted

```bash
# Check model files
ls -la models/

# Retrain if needed
make train
```

### Dependency Service Down
**Symptoms**: API can't connect to Redis/Postgres
**Solution**:
1. Check dependency service status
2. Restart dependency services first
3. Verify network connectivity

```bash
# Check Redis
docker exec mlops-redis redis-cli ping

# Check Postgres
docker exec mlops-postgres pg_isready
```

### Port Already in Use
**Symptoms**: Container fails to start with address in use
**Solution**:
1. Find and kill process using port
2. Change port in docker-compose

```bash
# Find process on port 8000
netstat -ano | findstr :8000
```

### Disk Space Full
**Symptoms**: Container can't write logs/data
**Solution**:
1. Clean up old Docker images/volumes
2. Remove old log files
3. Increase disk space

```bash
# Check disk usage
docker system df

# Clean up
docker system prune -a
```

## Recovery Verification

### 1. Health Check
```bash
curl http://localhost:8000/health
# Expected: {"status":"healthy","models_loaded":true,"features_available":true}
```

### 2. Smoke Test
```bash
curl "http://localhost:8000/recommend?customer_id=customer_000001&n=5"
# Should return recommendations
```

### 3. Check Metrics
- Verify Prometheus target is UP
- Check Grafana dashboard for errors
- Confirm request rate is normal

## Escalation

### If recovery fails after 5 minutes:
1. Check recent changes (deployments, config updates)
2. Roll back if recent deployment
3. Page on-call engineer

### If data loss suspected:
1. Check volume mounts
2. Verify data files integrity
3. Restore from backup if needed

## Post-Incident

1. Create incident report
2. Update runbook if new failure mode
3. Add monitoring for root cause
4. Schedule post-mortem if P1/P2

## Prevention

- Set up proper health checks in docker-compose
- Implement graceful shutdown
- Add startup probes
- Regular backup of model artifacts
- Monitor disk space and memory usage
