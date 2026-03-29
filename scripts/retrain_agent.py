import os
import sys
import shutil
import json
import time
from datetime import datetime
import subprocess

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class RetrainingAgent:
    """Autonomous agent for managing the Demand IQ model lifecycle."""
    
    def __init__(self, models_dir="models", versions_dir="models/versions"):
        self.models_dir = models_dir
        self.versions_dir = versions_dir
        os.makedirs(self.versions_dir, exist_ok=True)
        
    def archive_current_model(self):
        """Move existing models to the versioned archive."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_path = os.path.join(self.versions_dir, f"v_{timestamp}")
        os.makedirs(version_path, exist_ok=True)
        
        # Files to archive
        targets = [
            "lgbm_median.pkl", "lgbm_low.pkl", "lgbm_high.pkl", 
            "feature_columns.json", "training_metadata.json"
        ]
        
        archived_count = 0
        for target in targets:
            src = os.path.join(self.models_dir, target)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(version_path, target))
                archived_count += 1
        
        if archived_count > 0:
            print(f"[Agent] Archived {archived_count} model artifacts to {version_path}")
            return version_path
        return None

    def trigger_retrain(self, force_full=False):
        """Execute the training pipeline."""
        print(f"[Agent] Starting retraining event at {datetime.now().isoformat()}")
        
        # 1. Archive old weights
        self.archive_current_model()
        
        # 2. Run Feature Store Build
        print("[Agent] Rebuilding Feature Store...")
        fs_proc = subprocess.run([sys.executable, "scripts/build_feature_store.py"], capture_output=True, text=True)
        if fs_proc.returncode != 0:
            print(f"[Agent] ERROR during Feature Store build:\n{fs_proc.stderr}")
            return False
            
        # 3. Run Model Training
        print("[Agent] Training Global Cross-Series Model...")
        train_proc = subprocess.run([sys.executable, "scripts/train_global_model.py"], capture_output=True, text=True)
        if train_proc.returncode != 0:
            print(f"[Agent] ERROR during Model Training:\n{train_proc.stderr}")
            return False
            
        print("[Agent] SUCCESS: Model lifecycle update complete.")
        return True

    def health_check(self):
        """Determine if a bi-monthly retrain is needed based on file age."""
        metadata_path = os.path.join(self.models_dir, "training_metadata.json")
        if not os.path.exists(metadata_path):
            return True # Missing? Need to train.
            
        with open(metadata_path, "r") as f:
            meta = json.load(f)
            
        trained_at = datetime.fromisoformat(meta.get("trained_at"))
        days_since = (datetime.now() - trained_at).days
        
        print(f"[Agent] Model is {days_since} days old.")
        return days_since >= 60 # Bi-monthly rule

if __name__ == "__main__":
    agent = RetrainingAgent()
    
    # Logic for scheduled runs (if executed via cron/task scheduler)
    if "--check" in sys.argv:
        if agent.health_check():
            agent.trigger_retrain()
        else:
            print("[Agent] Model is still fresh. Skipping.")
    else:
        # Default manual trigger
        agent.trigger_retrain()
