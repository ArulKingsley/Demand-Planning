import os
import sys
from dotenv import load_dotenv
from pathlib import Path

# Add current dir to path
sys.path.append(os.getcwd())

load_dotenv()

try:
    from src.data_loader import load_m5
    from src.feature_engineer import engineer_features
    
    data_dir = os.getenv("M5_DATA_DIR")
    print(f"M5_DATA_DIR: {data_dir}")
    
    if not data_dir:
        print("ERROR: M5_DATA_DIR not set in .env")
        sys.exit(1)
        
    abs_data_dir = Path(data_dir).expanduser().resolve()
    print(f"Resolved path: {abs_data_dir}")
    
    if not abs_data_dir.exists():
        print(f"ERROR: Directory does not exist: {abs_data_dir}")
        sys.exit(1)

    print("Attempting to load data...")
    df = load_m5(data_dir)
    print(f"SUCCESS: Loaded {len(df)} rows")
    
    print("Testing feature engineering on 1000 rows...")
    df_f = engineer_features(df.head(1000))
    print(f"SUCCESS: Engineered shape {df_f.shape}")
    
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
