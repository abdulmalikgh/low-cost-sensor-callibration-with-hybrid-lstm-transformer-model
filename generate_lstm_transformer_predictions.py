"""
Generate predictions for lstm_transformer model using existing test data.
"""

import sys
from pathlib import Path
import numpy as np
import joblib
import keras
from saved_final_model import run_calibration_pipeline

# Configuration
SAVE_DIR = Path("saved_models")
DATA_PATH = Path("data/afriset_12_months_data.xlsx")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

def main():
    print("=" * 80)
    print("GENERATING LSTM_TRANSFORMER PREDICTIONS")
    print("=" * 80)

    for sensor in SENSORS:
        print(f"\nProcessing {sensor}...")

        # Check if artifacts already exist
        sensor_dir = SAVE_DIR / sensor
        artifacts_path = sensor_dir / "lstm_transformer_artifacts.pkl"

        if artifacts_path.exists():
            print(f"  ✓ Artifacts already exist for {sensor}")
            continue

        try:
            # Run the calibration pipeline for lstm_transformer
            print(f"  → Running lstm_transformer model...")
            model, artifacts, metrics = run_calibration_pipeline(
                DATA_PATH,
                sensor,
                model_type="lstm_transformer",
                return_predictions=True
            )

            print(f"  ✓ Successfully generated predictions for {sensor}")
            print(f"     Test MAE: {metrics['test'][2]:.4f}")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            continue

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)

if __name__ == "__main__":
    main()
