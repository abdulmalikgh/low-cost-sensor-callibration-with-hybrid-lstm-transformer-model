"""
Generate test predictions for all models to enable statistical testing.
Loads saved models and runs them on the test set.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import keras
from sklearn.preprocessing import StandardScaler

# Configuration
SAVE_DIR = Path("saved_models")
DATA_PATH = Path("data")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
ALL_MODELS = ["mlr", "rf", "svm", "xgboost", "lstm", "transformer", "lstm_transformer"]

def load_model(sensor: str, model_name: str):
    """Load a saved model"""
    sensor_dir = SAVE_DIR / sensor
    for ext in [".keras", ".h5", ".pkl"]:
        path = sensor_dir / f"{model_name}{ext}"
        if path.exists():
            if ext in [".keras", ".h5"]:
                return keras.models.load_model(path)
            return joblib.load(path)
    raise FileNotFoundError(f"{model_name} not found for sensor {sensor}")

def load_model_artifacts(sensor: str, model_name: str):
    """Load saved artifacts"""
    sensor_dir = SAVE_DIR / sensor
    artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
    if artifacts_path.exists():
        return joblib.load(artifacts_path)
    return None

def load_data_for_sensor(sensor: str):
    """Load and prepare test data for a sensor"""
    # Try to get from any existing model's artifacts
    for model in ["lstm", "transformer", "mlr"]:
        artifacts = load_model_artifacts(sensor, model)
        if artifacts and 'predictions' in artifacts:
            test_data = artifacts['predictions'].get('test', {})
            if 'y_true' in test_data:
                # Get scalers and test data
                scalers = artifacts.get('scalers', {})
                return test_data, scalers

    raise ValueError(f"Could not find test data for {sensor}")

def generate_predictions_for_model(sensor: str, model_name: str):
    """Generate test predictions for a specific model"""
    try:
        print(f"Processing {sensor} - {model_name}...")

        # Load model
        model = load_model(sensor, model_name)

        # Load artifacts to get test data
        artifacts = load_model_artifacts(sensor, model_name)

        # If artifacts already have predictions, skip
        if artifacts and 'predictions' in artifacts:
            test_preds = artifacts['predictions'].get('test', {})
            if 'y_pred' in test_preds and 'y_true' in test_preds:
                print(f"  ✓ {model_name} already has predictions")
                return True

        # Need to generate predictions - get test data from another model
        test_data, scalers = load_data_for_sensor(sensor)
        y_true = test_data['y_true']

        # We need the actual test features, not just y_true
        # Check if artifacts have the original test features
        if artifacts and 'predictions' in artifacts:
            test_info = artifacts['predictions'].get('test', {})
            if 'X_test' in test_info:
                X_test = test_info['X_test']
            else:
                print(f"  ✗ Missing X_test for {model_name}")
                return False
        else:
            print(f"  ✗ No artifacts found for {model_name}")
            return False

        # Generate predictions
        y_pred = model.predict(X_test)
        if hasattr(y_pred, 'flatten'):
            y_pred = y_pred.flatten()

        # Update artifacts with predictions
        if artifacts is None:
            artifacts = {'predictions': {}}
        if 'predictions' not in artifacts:
            artifacts['predictions'] = {}

        artifacts['predictions']['test'] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'X_test': X_test
        }

        # Save updated artifacts
        sensor_dir = SAVE_DIR / sensor
        artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
        joblib.dump(artifacts, artifacts_path)
        print(f"  ✓ Generated and saved predictions for {model_name}")
        return True

    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def main():
    print("=" * 80)
    print("GENERATING TEST PREDICTIONS FOR STATISTICAL TESTS")
    print("=" * 80)

    success_count = 0
    total_count = 0

    for sensor in SENSORS:
        print(f"\n{sensor}:")
        for model in ALL_MODELS:
            total_count += 1
            if generate_predictions_for_model(sensor, model):
                success_count += 1

    print("\n" + "=" * 80)
    print(f"Summary: {success_count}/{total_count} models processed successfully")
    print("=" * 80)

if __name__ == "__main__":
    main()
