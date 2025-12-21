-- PostgreSQL initialization script
-- Creates necessary tables for the MLOps platform

-- Feature drift logging table
CREATE TABLE IF NOT EXISTS feature_drift_log (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMP NOT NULL DEFAULT NOW(),
    feature_name VARCHAR(255) NOT NULL,
    drift_detected BOOLEAN NOT NULL DEFAULT FALSE,
    psi FLOAT,
    ks_pvalue FLOAT,
    mean_shift FLOAT,
    distribution_shift FLOAT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create index for faster queries
CREATE INDEX IF NOT EXISTS idx_drift_timestamp ON feature_drift_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_drift_feature ON feature_drift_log(feature_name);

-- Model metrics logging table
CREATE TABLE IF NOT EXISTS model_metrics_log (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMP NOT NULL DEFAULT NOW(),
    model_name VARCHAR(255) NOT NULL,
    model_version VARCHAR(50),
    metric_name VARCHAR(100) NOT NULL,
    metric_value FLOAT NOT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create index for model metrics
CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON model_metrics_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_metrics_model ON model_metrics_log(model_name);

-- Recommendation feedback table (for future A/B testing)
CREATE TABLE IF NOT EXISTS recommendation_feedback (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMP NOT NULL DEFAULT NOW(),
    customer_id VARCHAR(255) NOT NULL,
    article_id VARCHAR(255) NOT NULL,
    position INT,
    clicked BOOLEAN DEFAULT FALSE,
    purchased BOOLEAN DEFAULT FALSE,
    model_version VARCHAR(50),
    experiment_id VARCHAR(100),
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create index for feedback analysis
CREATE INDEX IF NOT EXISTS idx_feedback_timestamp ON recommendation_feedback(timestamp);
CREATE INDEX IF NOT EXISTS idx_feedback_customer ON recommendation_feedback(customer_id);

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO mlops;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO mlops;
