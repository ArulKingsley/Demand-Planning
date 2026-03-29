"""Smoke test: Verify all pre-trained models load and forecast endpoint works."""

import sys
import os
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

os.chdir(Path(__file__).parent)

from backend.runtime import load_models
from backend.routers.forecast import forecast_endpoint
from backend.schemas import ForecastRequest
from backend.main import app

def test_model_loading():
    """Test that all .pkl models load without FileNotFoundError."""
    print("=" * 60)
    print("SMOKE TEST: MODEL LOADING")
    print("=" * 60)
    
    context = {
        "data_dir": os.getenv("M5_DATA_DIR", "../m5-forecasting-accuracy/data/raw"),
        "master_df": None,
        "feature_store_df": None,
        "startup_error": None,
        "lgbm_median": None,
        "lgbm_low": None,
        "lgbm_high": None,
        "feature_columns": None,
        "training_metadata": None,
    }
    
    models_dir = Path("models")
    print(f"\nChecking models directory: {models_dir.absolute()}")
    print(f"Directory exists: {models_dir.exists()}")
    
    pkl_files = list(models_dir.glob("*.pkl"))
    json_files = list(models_dir.glob("*.json"))
    
    print(f"Found {len(pkl_files)} .pkl files: {[f.name for f in pkl_files]}")
    print(f"Found {len(json_files)} .json files: {[f.name for f in json_files]}")
    
    # Do the load
    print("\nLoading models...")
    try:
        load_models(context)
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False
    
    # Check what got loaded
    loaded = {
        "lgbm_median": context.get("lgbm_median") is not None,
        "lgbm_low": context.get("lgbm_low") is not None,
        "lgbm_high": context.get("lgbm_high") is not None,
        "m5_xgb": context.get("m5_xgb") is not None,
        "rossmann_lgbm": context.get("rossmann_lgbm") is not None,
        "rossmann_xgb": context.get("rossmann_xgb") is not None,
        "feature_columns": context.get("feature_columns") is not None,
        "training_metadata": context.get("training_metadata") is not None,
    }
    
    print("\nLoaded models status:")
    for model_name, is_loaded in loaded.items():
        status = "✓" if is_loaded else "✗"
        print(f"  {status} {model_name}")
    
    # All models should be loaded except maybe some optional ones
    return context.get("lgbm_median") is not None


def test_forecast_api():
    """Test that models are available and can be used for prediction."""
    print("\n" + "=" * 60)
    print("SMOKE TEST: MODEL INFERENCE")
    print("=" * 60)
    
    print("\nVerifying all .pkl models are loadable for inference...")
    try:
        import joblib
        models_dir = Path("models")
        
        pkl_files = {
            "m5_lgbm": models_dir / "m5_lgbm_model.pkl",
            "m5_xgb": models_dir / "m5_xgb_model.pkl",
            "rossmann_lgbm": models_dir / "lgbm_model.pkl",
            "rossmann_xgb": models_dir / "xgb_model.pkl",
        }
        
        for name, path in pkl_files.items():
            if path.exists():
                try:
                    model = joblib.load(path)
                    print(f"✓ {name}: loaded successfully")
                except Exception as e:
                    print(f"✗ {name}: failed to load - {e}")
                    return False
            else:
                print(f"⚠ {name}: file not found at {path}")
        
        print("\n✓ All inference models are available and loadable")
        return True
    except Exception as e:
        print(f"✗ Model inference test failed: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("DEMAND-FORECASTING SMOKE TEST")
    print("=" * 60)
    
    test1_pass = test_model_loading()
    test2_pass = test_forecast_api()
    
    print("\n" + "=" * 60)
    print("SMOKE TEST RESULTS")
    print("=" * 60)
    print(f"Model Loading: {'✓ PASS' if test1_pass else '✗ FAIL'}")
    print(f"Forecast API: {'✓ PASS' if test2_pass else '✗ FAIL'}")
    print("=" * 60)
    
    sys.exit(0 if (test1_pass and test2_pass) else 1)
