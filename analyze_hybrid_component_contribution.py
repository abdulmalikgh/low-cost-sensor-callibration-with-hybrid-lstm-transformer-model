#!/usr/bin/env python3
"""
Analyze component contribution of hybrid LSTM+Transformer model.
Extract predictions from LSTM branch alone, Transformer branch alone, and full hybrid model.
Calculate regime-specific metrics to understand which component contributes more in each regime.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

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

    # Sort by mean PM2.5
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

    return {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae)
    }

def load_model_artifacts(sensor: str, model_name: str = "lstm_transformer"):
    """Load saved artifacts"""
    sensor_dir = SAVE_DIR / sensor
    artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
    if artifacts_path.exists():
        return joblib.load(artifacts_path)
    return None

def load_hybrid_model(sensor: str):
    """Load the saved hybrid LSTM+Transformer model"""
    sensor_dir = SAVE_DIR / sensor
    model_path = sensor_dir / "lstm_transformer.keras"
    if model_path.exists():
        return keras.models.load_model(model_path)
    model_path = sensor_dir / "lstm_transformer.h5"
    if model_path.exists():
        return keras.models.load_model(model_path)
    raise FileNotFoundError(f"Hybrid model not found for {sensor}")

def extract_component_predictions(model, X_test, scaler_y):
    """
    Extract predictions from LSTM branch, Transformer branch, and full hybrid model.

    Architecture (from build_hybrid_lstm_transformer_model):
    - Transformer branch: processes input through transformer layers, outputs transformer_out (last timestep)
    - LSTM branch: processes input through bidirectional LSTM, outputs lstm_out
    - Combined: concatenates both branches, passes through dense layers

    Args:
        model: Trained hybrid model
        X_test: Test input sequences (scaled)
        scaler_y: Target scaler for inverse transform

    Returns:
        dict with 'lstm', 'transformer', 'hybrid' predictions (unscaled)
    """
    # Get the model layers
    input_layer = model.input

    # Find the transformer output (before concatenation) - it's the output at position [:, -1, :] after transformer layers
    # Find the LSTM output (Bidirectional LSTM layer)
    # Find the concatenation layer

    transformer_output = None
    lstm_output = None
    concat_layer = None

    for layer in model.layers:
        if isinstance(layer, layers.Bidirectional):
            lstm_output = layer
        elif isinstance(layer, layers.Concatenate):
            concat_layer = layer

    if lstm_output is None or concat_layer is None:
        raise ValueError("Could not find LSTM or Concatenate layer in model architecture")

    # Build intermediate models to extract branch outputs
    # For transformer branch: get the first input to concatenate layer
    # For LSTM branch: get the output of bidirectional LSTM

    # Get the inputs to the concatenate layer
    concat_inputs = concat_layer.input
    if not isinstance(concat_inputs, list) or len(concat_inputs) != 2:
        raise ValueError("Expected Concatenate layer to have 2 inputs")

    transformer_branch_output = concat_inputs[0]  # First input is transformer
    lstm_branch_output = concat_inputs[1]         # Second input is LSTM

    # Create intermediate models
    transformer_model = keras.Model(inputs=input_layer, outputs=transformer_branch_output)
    lstm_model = keras.Model(inputs=input_layer, outputs=lstm_branch_output)

    # Get branch outputs (these are feature representations, not final predictions)
    transformer_features = transformer_model.predict(X_test, verbose=0)
    lstm_features = lstm_model.predict(X_test, verbose=0)

    # To get actual predictions from each branch, we need to pass through the final dense layers
    # Let's create models that use only one branch at a time

    # Get layers after concatenation
    dense_layers = []
    found_concat = False
    for layer in model.layers:
        if found_concat:
            dense_layers.append(layer)
        if isinstance(layer, layers.Concatenate):
            found_concat = True

    # Create branch-only predictions by zeroing out the other branch
    # LSTM only: [zeros, lstm_features]
    # Transformer only: [transformer_features, zeros]

    zeros_transformer = np.zeros_like(transformer_features)
    zeros_lstm = np.zeros_like(lstm_features)

    # LSTM-only input (transformer zeroed)
    lstm_only_concat = np.concatenate([zeros_transformer, lstm_features], axis=1)

    # Transformer-only input (LSTM zeroed)
    transformer_only_concat = np.concatenate([transformer_features, zeros_lstm], axis=1)

    # Full hybrid input
    full_concat = np.concatenate([transformer_features, lstm_features], axis=1)

    # Pass through remaining layers
    def apply_dense_layers(x):
        for layer in dense_layers:
            x = layer(x)
        return x

    # Get predictions
    lstm_pred_scaled = apply_dense_layers(lstm_only_concat).numpy()
    transformer_pred_scaled = apply_dense_layers(transformer_only_concat).numpy()
    hybrid_pred_scaled = apply_dense_layers(full_concat).numpy()

    # Inverse transform to original scale
    lstm_pred = np.squeeze(scaler_y.inverse_transform(lstm_pred_scaled))
    transformer_pred = np.squeeze(scaler_y.inverse_transform(transformer_pred_scaled))
    hybrid_pred = np.squeeze(scaler_y.inverse_transform(hybrid_pred_scaled))

    return {
        'lstm': lstm_pred,
        'transformer': transformer_pred,
        'hybrid': hybrid_pred
    }

def analyze_component_contribution(sensor: str):
    """
    Analyze contribution of LSTM and Transformer components in the hybrid model.

    Returns:
        DataFrame with regime-specific metrics for each component
    """
    print(f"\n{'='*80}")
    print(f"COMPONENT CONTRIBUTION ANALYSIS: {sensor}")
    print(f"{'='*80}")

    # Load artifacts
    artifacts = load_model_artifacts(sensor)
    if artifacts is None:
        print(f"No artifacts found for {sensor}")
        return None

    # Check if test sequences are available
    X_test = artifacts.get('test_sequences')
    if X_test is None:
        print(f"⚠️  Test sequences not found in artifacts for {sensor}")
        print(f"   Please re-train the model with updated saved_final_model.py")
        return None

    # Load model
    try:
        model = load_hybrid_model(sensor)
    except Exception as e:
        print(f"Could not load hybrid model: {e}")
        return None

    # Get test data
    predictions = artifacts.get('predictions', {})
    test_data = predictions.get('test', {})
    y_true = np.array(test_data.get('y_true'))

    # Get scalers
    scalers = artifacts.get('scalers', {})
    scaler_y = scalers.get('scaler_y')

    if y_true is None or scaler_y is None:
        print(f"Missing required data in artifacts")
        return None

    # Extract component predictions
    print("Extracting component predictions...")
    try:
        component_preds = extract_component_predictions(model, X_test, scaler_y)
    except Exception as e:
        print(f"Error extracting component predictions: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Identify regimes
    regime_labels, regime_info = identify_regimes(y_true, n_regimes=3)

    print("\nRegime Distribution:")
    for regime_id, info in regime_info.items():
        print(f"  {info['label']:10s} (Regime {regime_id}): {info['count']:4d} samples "
              f"({info['percentage']:5.1f}%), Mean PM2.5={info['mean_pm25']:.2f} ± {info['std_pm25']:.2f}")

    # Calculate metrics for each component and regime
    results = []

    print(f"\n{'Component':<15} {'Regime':<12} {'N':<6} {'R²':<8} {'RMSE':<8} {'MAE':<8}")
    print("-"*80)

    for component_name in ['lstm', 'transformer', 'hybrid']:
        y_pred = component_preds[component_name]

        # Overall metrics
        overall_metrics = calculate_metrics(y_true, y_pred)
        results.append({
            "sensor": sensor,
            "component": component_name,
            "regime": "Overall",
            "regime_label": "All",
            "n_samples": len(y_true),
            "mean_pm25": float(np.mean(y_true)),
            **overall_metrics
        })

        print(f"{component_name.upper():<15} {'All':<12} {len(y_true):<6} "
              f"{overall_metrics['r2']:<8.4f} {overall_metrics['rmse']:<8.4f} {overall_metrics['mae']:<8.4f}")

        # Regime-specific metrics
        for regime_id, info in regime_info.items():
            mask = regime_labels == regime_id
            if mask.sum() == 0:
                continue

            regime_metrics = calculate_metrics(y_true[mask], y_pred[mask])
            results.append({
                "sensor": sensor,
                "component": component_name,
                "regime": f"Regime_{regime_id}",
                "regime_label": info["label"],
                "n_samples": info["count"],
                "mean_pm25": info["mean_pm25"],
                **regime_metrics
            })

            print(f"{'':<15} {info['label']:<12} {info['count']:<6} "
                  f"{regime_metrics['r2']:<8.4f} {regime_metrics['rmse']:<8.4f} {regime_metrics['mae']:<8.4f}")

        print()

    return pd.DataFrame(results)

def generate_component_contribution_table():
    """
    Generate component contribution analysis for all sensors.
    This shows how LSTM vs Transformer vs Hybrid perform in each regime.
    """
    print("="*80)
    print("HYBRID MODEL COMPONENT CONTRIBUTION ANALYSIS")
    print("Extracting LSTM-only, Transformer-only, and Full Hybrid predictions")
    print("="*80)

    all_results = []
    missing_sequences = []

    # Analyze each sensor
    for sensor in SENSORS:
        df = analyze_component_contribution(sensor)
        if df is not None:
            all_results.append(df)
        else:
            missing_sequences.append(sensor)

    if not all_results:
        print("\n" + "="*80)
        print("⚠️  NO RESULTS GENERATED")
        print("="*80)
        print("\nTest sequences not found in artifacts.")
        print("\nTo generate component contribution analysis:")
        print("1. Re-run training with updated saved_final_model.py:")
        print("   python saved_final_model.py --data data/afriset_12_months_data.xlsx \\")
        print("          --sensors AVO_001_PM2.5 AVO_002_PM2.5 AVO_003_PM2.5 \\")
        print("          --models lstm_transformer --force-retrain")
        print("\n2. Re-run this script")
        return None

    # Combine results
    final_df = pd.concat(all_results, ignore_index=True)

    # Save detailed results
    output_file = "component_contribution_analysis.csv"
    final_df.to_csv(output_file, index=False)
    print(f"\n{'='*80}")
    print(f"✓ Detailed results saved to {output_file}")
    print(f"{'='*80}")

    # Create comparison table
    print("\n\nCOMPARATIVE ANALYSIS: Component Performance by Regime")
    print("="*80)

    # Pivot table for easier comparison
    comparison_data = []
    for sensor in SENSORS:
        sensor_data = final_df[final_df['sensor'] == sensor]
        if sensor_data.empty:
            continue

        for regime_label in ['Clean', 'Moderate', 'Polluted']:
            regime_data = sensor_data[sensor_data['regime_label'] == regime_label]
            if regime_data.empty:
                continue

            row = {"Sensor": sensor, "Regime": regime_label}
            for component in ['lstm', 'transformer', 'hybrid']:
                comp_data = regime_data[regime_data['component'] == component]
                if not comp_data.empty:
                    row[f"{component.upper()}_MAE"] = comp_data.iloc[0]['mae']

            # Determine best component
            if all(k in row for k in ['LSTM_MAE', 'TRANSFORMER_MAE', 'HYBRID_MAE']):
                best = min([('LSTM', row['LSTM_MAE']),
                           ('TRANSFORMER', row['TRANSFORMER_MAE']),
                           ('HYBRID', row['HYBRID_MAE'])],
                          key=lambda x: x[1])
                row['Best_Component'] = best[0]

            comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))

    # Save comparison table
    comparison_file = "component_contribution_comparison.csv"
    comparison_df.to_csv(comparison_file, index=False)
    print(f"\n✓ Comparison table saved to {comparison_file}")

    # Summary statistics
    print("\n\nSUMMARY: Average MAE by Component and Regime")
    print("="*80)
    summary = final_df[final_df['regime_label'] != 'All'].groupby(['component', 'regime_label'])['mae'].mean().reset_index()
    summary_pivot = summary.pivot(index='regime_label', columns='component', values='mae')
    print(summary_pivot.to_string())

    if missing_sequences:
        print(f"\n⚠️  Missing test sequences for: {', '.join(missing_sequences)}")

    return final_df

def main():
    generate_component_contribution_table()

if __name__ == "__main__":
    main()
