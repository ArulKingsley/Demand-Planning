import os
import sys

# Change dir to root so imports work
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import train_prophet_model

to_train = [
    ("FOODS_1_001", "CA_2"), ("FOODS_1_001", "CA_3"),
    ("FOODS_1_001", "TX_1"), ("FOODS_1_001", "TX_2"), ("FOODS_1_001", "TX_3"),
    ("FOODS_1_001", "WI_1"), ("FOODS_1_001", "WI_2"),
    
    # Other categories
    ("HOBBIES_1_001", "CA_1"), ("HOBBIES_1_001", "TX_1"),
    ("HOUSEHOLD_1_001", "CA_1"), ("HOUSEHOLD_1_001", "TX_1"),
    ("FOODS_2_001", "CA_1"),
    ("HOUSEHOLD_2_001", "CA_1"),
]

completed = 0
for item, store in to_train:
    print(f"Starting API-level training for {item} in {store}...")
    try:
        train_prophet_model(item, store)
        print(f"[OK] Trained {item} {store}")
        completed += 1
    except Exception as e:
        print(f"[ERROR] Failed {item} {store}: {e}")

print(f"Batch complete. Valid models generated: {completed}/{len(to_train)}")
