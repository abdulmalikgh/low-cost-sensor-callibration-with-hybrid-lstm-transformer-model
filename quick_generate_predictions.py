"""
Quick script to generate lstm_transformer predictions from the saved model.
Uses existing test data from other model artifacts.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import keras

# Configuration
SAVE_DIR = Path("saved_models")
DATA_PATH = Path("data/afriset_12_months_data.xlsx")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
SEQ_LENGTH = 24

def load_data(data_path: Path, sensor: str):
    """Load and prepare data for a sensor"""
    df = pd.read_excel(data_path)
    df = df[df['Sensor'] == sensor].copy()
    df = df.drop(columns=['Sensor'])
    df = df.dropna()

    feature_cols = [c for c in df.columns if c != 'PM2.5']
    X = df[feature_cols].values
    y = df['PM2.5'].values

    return X, y

def sequence_builder(data, seq_length):
    """Build sequences for deep learning models"""
    X_seq = []
    for i in range(len(data) - seq_length + 1):
        X_seq.append(data[i:i + seq_length])
    return np.array(X_seq)

def main():
    print("=" * 80)
    print("GENERATING LSTM_TRANSFORMER PREDICTIONS FROM SAVED MODELS")
    print("=" * 80)

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    for sensor in SENSORS:
        print(f"\n{sensor}:")
        sensor_dir = SAVE_DIR / sensor

        # Check if artifacts already exist
        artifacts_path = sensor_dir / "lstm_transformer_artifacts.pkl"
        if artifacts_path.exists():
            print(f"  ✓ Artifacts already exist")
            continue

        try:
            # Load the saved model
            model_path = sensor_dir / "lstm_transformer.keras"
            if not model_path.exists():
                print(f"  ✗ Model not found")
                continue

            model = keras.models.load_model(model_path)
            print(f"  ✓ Loaded model")

            # Load reference artifacts to get scalers
            lstm_artifacts = joblib.load(sensor_dir / "lstm_artifacts.pkl")
            scalers = lstm_artifacts.get('scalers', {})
            scaler_X = scalers.get('scaler_X')
            scaler_y = scalers.get('scaler_y')

            if scaler_X is None or scaler_y is None:
                print(f"  ✗ Scalers not found")
                continue

            # Load and prepare data
            X, y = load_data(DATA_PATH, sensor)

            # Split data (same way as training)
            X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
                X, y, test_size=0.2, shuffle=False
            )

            X_train_val, X_val_raw, y_train_val, y_val_raw = train_test_split(
                X_train_raw, y_train_raw, test_size=0.2, shuffle=False
            )

            # Scale data
            X_test_scaled = scaler_X.transform(X_test_raw)
            y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1))

            # Build sequences
            X_test_3d = sequence_builder(X_test_scaled, SEQ_LENGTH)
            X_test_2d = X_test_scaled[SEQ_LENGTH - 1:]

            # Generate predictions
            y_test_pred_scaled = model.predict(X_test_3d, X_test_2d, verbose=0)
            y_test_pred = np.squeeze(scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1)))

            # Get true values
            y_test_true = y_test_raw[SEQ_LENGTH - 1:]

            # Calculate metrics
            mae = np.mean(np.abs(y_test_true - y_test_pred))
            rmse = np.sqrt(np.mean((y_test_true - y_test_pred) ** 2))

            print(f"  ✓ Generated predictions (MAE: {mae:.4f}, RMSE: {rmse:.4f})")

            # Save artifacts
            artifacts = {
                'model_type': 'lstm_transformer',
                'is_deep': True,
                'scalers': scalers,
                'predictions': {
                    'test': {
                        'y_true': y_test_true,
                        'y_pred': y_test_pred
                    }
                }
            }

            joblib.dump(artifacts, artifacts_path)
            print(f"  ✓ Saved artifacts")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)

if __name__ == "__main__":
    main()
