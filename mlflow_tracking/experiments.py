"""MLflow experiment tracking wrappers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow
import lightgbm as lgb
from dotenv import load_dotenv

load_dotenv()


def setup_mlflow_experiment(experiment_name: str = "M5_Demand_Forecasting") -> str:
    """Initialize MLflow tracking URI and create/get the experiment ID.
    
    If the specified tracking URI doesn't exist, it will be created locally.
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    
    # Ensure local path exists if using local filesystem tracking
    if tracking_uri.startswith("./") or tracking_uri.startswith("../"):
        Path(tracking_uri).mkdir(parents=True, exist_ok=True)
        
        # MLflow requires file:// paths for local absolute dirs or relative paths
        # We'll just use the raw path but resolve it to absolute so it's resilient to cwd
        tracking_uri = f"file://{Path(tracking_uri).resolve()}"

    mlflow.set_tracking_uri(tracking_uri)
    
    # Create or get experiment
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id
        
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def log_lightgbm_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    model: lgb.Booster,
    feature_names: list[str] | None = None,
) -> None:
    """Log parameters, metrics, and the Booster artifact to a single MLflow run.
    
    Args:
        run_name: Name of the run (e.g. 'LGBM_Quantile_P50')
        params: Hyperparameters used for training
        metrics: Evaluation metrics like WRMSSE, RMSE, MAE
        model: The trained LightGBM Booster
        feature_names: Optional list of features used to train the model
    """
    with mlflow.start_run(run_name=run_name):
        # 1. Log hyperparameters
        mlflow.log_params(params)
        
        # 2. Log evaluation metrics
        mlflow.log_metrics(metrics)
        
        # 3. Log model artifact
        mlflow.lightgbm.log_model(
            lgb_model=model,
            artifact_path="lgbm-model",
        )
        
        # 4. Optional: Log feature importance as a dictionary if features are provided
        if feature_names is not None:
            importance = model.feature_importance(importance_type="gain")
            importance_map = dict(zip(feature_names, importance, strict=False))
            # Keep top 20 most important
            top_features = dict(sorted(importance_map.items(), key=lambda x: x[1], reverse=True)[:20])
            mlflow.log_dict(top_features, "feature_importance_gain.json")
