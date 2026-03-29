FROM python:3.11-slim

WORKDIR /app

# Install native dependencies required for LightGBM and other C-bindings
RUN apt-get update && apt-get install -y \
    libgomp1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and scripts
COPY api_integrations/ api_integrations/
COPY backend/ backend/
COPY src/ src/
COPY scripts/ scripts/

# Create persistent directories
RUN mkdir -p /app/data/m5 /app/models /app/mlflow_tracking

# Copy entrypoint script
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh

# Environment variables
ENV PYTHONPATH=/app
ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

ENTRYPOINT ["/app/docker-entrypoint.sh"]
