#!/bin/bash
set -e

echo "====================================================="
echo "DEMAND IQ INTELLIGENCE: INITIALIZING BOOT SEQUENCE"
echo "====================================================="

# Check if feature store Parquet exists
if [ ! -f "models/feature_store.parquet" ]; then
    echo "[!] Feature store missing. Triggering automated build sequence..."
    
    # We trigger the train and feature store sequentially
    python scripts/train_global_model.py
    python scripts/build_feature_store.py
else
    echo "[✓] Feature store verified. Skipping dataset creation."
fi

echo "====================================================="
echo "DEMAND IQ INTELLIGENCE: BRINGING API ONLINE"
echo "====================================================="

# Launch FastAPI Uvicorn via python module
exec python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
