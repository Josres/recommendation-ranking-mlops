FROM python:3.11-slim

WORKDIR /app

# Set environment variables for Polars CPU compatibility
ENV POLARS_SKIP_CPU_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall polars -y && \
    pip install --no-cache-dir "polars[rtcompat]"

# Copy application code
COPY src/ ./src/
COPY feature_store/ ./feature_store/

# Expose port
EXPOSE 8000

# Run the API
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
