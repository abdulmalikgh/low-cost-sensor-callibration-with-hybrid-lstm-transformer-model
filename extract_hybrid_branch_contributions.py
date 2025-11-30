#!/usr/bin/env python3
"""
Extract and analyze individual branch contributions from the hybrid LSTM+Transformer model.

This script:
1. Loads the trained hybrid model
2. Extracts intermediate outputs from LSTM branch and Transformer branch
3. Creates branch-specific predictions by using each branch individually
4. Calculates regime-specific metrics for each branch contribution
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
import joblib
import tensorflow as tf
from tensorflow import keras

# Configuration
SAVE_DIR = Path("saved_models")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
SEED = 42

def get_regime_name(mean_pm25: float) -> str:
    """Classify PM2.5 concentration into regime"""
    if mean_pm25 < 15:
        return "Clean"
    if mean_pm25 < 35:
        return "Moderate"
    return "Polluted"

def identify_regimes(y_true: np.ndarray, n_regimes: int = 3):
    """Identify pollution regimes using GMM clustering"""
    data_for_clustering = y_true.reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_regimes, random_state=SEED)
    regime_labels = gmm.fit_predict(data_for_clustering)

    regime_info = {}
    for regime in range(n_regimes):
        mask = regime_labels == regime
        mean_pm25 = float(np.mean(y_true[mask]))
        regime_info[regime] = {
            "regime_id": regime,
            "label": get_regime_name(mean_pm25),
            "mean_pm25": mean_pm25,
            "std_pm25": float(np.std(y_true[mask])),
            "count": int(mask.sum()),
            "percentage": float(mask.sum() / len(y_true) * 100)
        }

    regime_info = dict(sorted(regime_info.items(), key=lambda x: x[1]["mean_pm25"]))
    return regime_labels, regime_info

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Calculate R², RMSE, and MAE"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {"r2": float(r2), "rmse": float(rmse), "mae": float(mae)}

def load_artifacts(sensor: str):
    """Load saved artifacts"""
    sensor_dir = SAVE_DIR / sensor
    artifacts_path = sensor_dir / f"lstm_transformer_artifacts.pkl"
    if artifacts_path.exists():
        return joblib.load(artifacts_path)
    return None

def load_hybrid_model(sensor: str):
    """Load the saved hybrid model"""
    sensor_dir = SAVE_DIR / sensor
    for ext in [".keras", ".h5"]:
        model_path = sensor_dir / f"lstm_transformer{ext}"
        if model_path.exists():
            return keras.models.load_model(model_path)
    raise FileNotFoundError(f"Hybrid model not found for {sensor}")

def reconstruct_test_sequences(sensor: str, seq_length: int = 24):
    """
    Reconstruct test sequences from saved data.

    This uses the same preprocessing pipeline as the training script.
    """
    from saved_final_model import load_and_clean, create_features, sequence_builder
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import RobustScaler

    # Load data
    data_path = Path("data/afriset_12_months_data.xlsx")
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)

    X = dfc[features].values
    y = dfc["FEM_T640_PM2.5"].values

    # Split same way as training
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Get artifacts to use same scalers
    artifacts = load_artifacts(sensor)
    if artifacts is None:
        raise ValueError(f"No artifacts for {sensor}")

    scaler_X = artifacts['scalers']['scaler_X']
    scaler_y = artifacts['scalers']['scaler_y']

    # Scale test data
    X_test_scaled = scaler_X.transform(X_test_raw)

    # Build sequences
    X_test_sequences = sequence_builder(X_test_scaled, seq_length)

    # Get true predictions from artifacts
    y_test_true = artifacts['predictions']['test']['y_true']

    return X_test_sequences, y_test_true, scaler_y

def extract_branch_predictions(model, X_test_sequences, scaler_y):
    """
    Extract predictions from LSTM branch, Transformer branch, and combined.

    Hybrid model architecture:
    - inputs → Dense(model_dim) → x
    - x → Transformer layers → transformer_out (shape: [batch, model_dim])
    - inputs → Bidirectional LSTM → lstm_out (shape: [batch, lstm_units*2])
    - Concatenate([transformer_out, lstm_out]) → combined
    - combined → Dense layers → final output

    We'll extract intermediate features and create branch-specific predictions.
    """

    # Find key layers
    concat_layer = None
    lstm_layer = None

    for layer in model.layers:
        if isinstance(layer, keras.layers.Concatenate):
            concat_layer = layer
        if isinstance(layer, keras.layers.Bidirectional):
            lstm_layer = layer

    if concat_layer is None or lstm_layer is None:
        raise ValueError("Could not find required layers in model")

    # Get inputs to concatenate layer (these are the branch outputs)
    concat_inputs = concat_layer.input
    if not isinstance(concat_inputs, list) or len(concat_inputs) != 2:
        raise ValueError("Expected 2 inputs to Concatenate layer")

    transformer_features = concat_inputs[0]  # Transformer branch output
    lstm_features = concat_inputs[1]         # LSTM branch output

    # Create models to extract branch features
    input_layer = model.input
    transformer_model = keras.Model(inputs=input_layer, outputs=transformer_features)
    lstm_model = keras.Model(inputs=input_layer, outputs=lstm_features)

    # Extract features
    print("  Extracting transformer branch features...")
    trans_feats = transformer_model.predict(X_test_sequences, verbose=0)

    print("  Extracting LSTM branch features...")
    lstm_feats = lstm_model.predict(X_test_sequences, verbose=0)

    print("  Calculating branch-specific predictions...")

    # Find layers after concatenation
    post_concat_layers = []
    found_concat = False
    for layer in model.layers:
        if found_concat and not isinstance(layer, keras.layers.Concatenate):
            post_concat_layers.append(layer)
        if isinstance(layer, keras.layers.Concatenate):
            found_concat = True

    # Create branch-only predictions by zeroing out other branch
    zeros_trans = np.zeros_like(trans_feats)
    zeros_lstm = np.zeros_like(lstm_feats)

    # LSTM-only: [zeros, lstm_features]
    lstm_only_input = np.concatenate([zeros_trans, lstm_feats], axis=1)

    # Transformer-only: [transformer_features, zeros]
    trans_only_input = np.concatenate([trans_feats, zeros_lstm], axis=1)

    # Full hybrid: [transformer_features, lstm_features]
    full_input = np.concatenate([trans_feats, lstm_feats], axis=1)

    # Apply post-concat layers
    def apply_layers(x):
        for layer in post_concat_layers:
            x = layer(x)
        return x.numpy()

    lstm_pred_scaled = apply_layers(tf.constant(lstm_only_input, dtype=tf.float32))
    trans_pred_scaled = apply_layers(tf.constant(trans_only_input, dtype=tf.float32))
    hybrid_pred_scaled = apply_layers(tf.constant(full_input, dtype=tf.float32))

    # Inverse transform
    lstm_pred = np.squeeze(scaler_y.inverse_transform(lstm_pred_scaled))
    trans_pred = np.squeeze(scaler_y.inverse_transform(trans_pred_scaled))
    hybrid_pred = np.squeeze(scaler_y.inverse_transform(hybrid_pred_scaled))

    return {
        'lstm_branch': lstm_pred,
        'transformer_branch': trans_pred,
        'hybrid': hybrid_pred
    }

def analyze_branch_contribution(sensor: str):
    """Analyze contribution of each branch in the hybrid model"""

    print(f"\n{'='*80}")
    print(f"ANALYZING HYBRID BRANCHES: {sensor}")
    print(f"{'='*80}")

    try:
        # Load model and data
        print("Loading model and reconstructing test data...")
        model = load_hybrid_model(sensor)
        X_test, y_true, scaler_y = reconstruct_test_sequences(sensor)

        print(f"Test samples: {len(y_true)}")

        # Extract branch predictions
        branch_preds = extract_branch_predictions(model, X_test, scaler_y)

        # Identify regimes
        regime_labels, regime_info = identify_regimes(y_true, n_regimes=3)

        print("\nRegime Distribution:")
        for regime_id, info in regime_info.items():
            print(f"  {info['label']:10s}: {info['count']:4d} samples ({info['percentage']:5.1f}%)")

        # Calculate metrics
        results = []

        print(f"\n{'Branch':<20} {'Regime':<12} {'N':<6} {'MAE':<8} {'RMSE':<8} {'R²':<8}")
        print("-"*80)

        for branch_name in ['lstm_branch', 'transformer_branch', 'hybrid']:
            y_pred = branch_preds[branch_name]

            # Overall
            overall = calculate_metrics(y_true, y_pred)
            results.append({
                "sensor": sensor,
                "branch": branch_name,
                "regime": "All",
                "n_samples": len(y_true),
                "mean_pm25": float(np.mean(y_true)),
                **overall
            })

            display_name = branch_name.replace('_', ' ').title()
            print(f"{display_name:<20} {'All':<12} {len(y_true):<6} "
                  f"{overall['mae']:<8.4f} {overall['rmse']:<8.4f} {overall['r2']:<8.4f}")

            # By regime
            for regime_id, info in regime_info.items():
                mask = regime_labels == regime_id
                if mask.sum() == 0:
                    continue

                regime_metrics = calculate_metrics(y_true[mask], y_pred[mask])
                results.append({
                    "sensor": sensor,
                    "branch": branch_name,
                    "regime": info['label'],
                    "n_samples": info['count'],
                    "mean_pm25": info['mean_pm25'],
                    **regime_metrics
                })

                print(f"{'':<20} {info['label']:<12} {info['count']:<6} "
                      f"{regime_metrics['mae']:<8.4f} {regime_metrics['rmse']:<8.4f} "
                      f"{regime_metrics['r2']:<8.4f}")
            print()

        return pd.DataFrame(results)

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    print("="*80)
    print("HYBRID MODEL BRANCH CONTRIBUTION ANALYSIS")
    print("="*80)

    all_results = []

    for sensor in SENSORS:
        df = analyze_branch_contribution(sensor)
        if df is not None:
            all_results.append(df)

    if not all_results:
        print("\n✗ No results generated")
        return

    # Combine and save
    final_df = pd.concat(all_results, ignore_index=True)
    output_file = "hybrid_branch_contribution.csv"
    final_df.to_csv(output_file, index=False)

    print(f"\n{'='*80}")
    print(f"✓ Results saved to {output_file}")
    print(f"{'='*80}")

    # Summary table
    print("\n\nSUMMARY: MAE by Branch and Regime (Averaged across sensors)")
    print("="*80)

    regime_data = final_df[final_df['regime'] != 'All']
    summary = regime_data.groupby(['branch', 'regime'])['mae'].mean().reset_index()
    summary_pivot = summary.pivot(index='regime', columns='branch', values='mae')
    summary_pivot = summary_pivot[['lstm_branch', 'transformer_branch', 'hybrid']]

    print(summary_pivot.to_string())
    print()

if __name__ == "__main__":
    main()
