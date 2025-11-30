#!/usr/bin/env python3
"""
Generate regime-specific metrics for LSTM, Transformer, and Hybrid LSTM+Transformer models.
Uses test set predictions to analyze performance across pollution regimes (Clean, Moderate, Polluted).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
import joblib
import keras

# Configuration
SAVE_DIR = Path("saved_models")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
MODELS = ["lstm", "transformer", "lstm_transformer"]
SEED = 42

def get_regime_name(mean_pm25: float) -> str:
    """Classify PM2.5 concentration into regime"""
    if mean_pm25 < 15:
        return "Clean"
    if mean_pm25 < 35:
        return "Moderate"
    return "Polluted"

def identify_regimes(y_true: np.ndarray, n_regimes: int = 3):
    """
    Identify pollution regimes using GMM clustering on true PM2.5 values.

    Returns:
        regime_labels: Array of regime assignments for each sample
        regime_info: Dictionary with statistics for each regime
    """
    # Use first feature (sensor reading) if available, otherwise just use y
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

    # Sort by mean PM2.5 for consistent ordering
    regime_info = dict(sorted(regime_info.items(), key=lambda x: x[1]["mean_pm25"]))

    return regime_labels, regime_info

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Calculate R², RMSE, and MAE"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae)
    }

def load_model_artifacts(sensor: str, model_name: str):
    """Load saved artifacts (predictions, scalers, etc.)"""
    sensor_dir = SAVE_DIR / sensor
    artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
    if artifacts_path.exists():
        return joblib.load(artifacts_path)
    return None

def get_test_predictions(sensor: str, model_name: str):
    """Get test predictions and ground truth for a model"""
    artifacts = load_model_artifacts(sensor, model_name)
    if artifacts is None:
        raise ValueError(f"No artifacts found for {model_name} on {sensor}")

    predictions = artifacts.get('predictions', {})
    test_data = predictions.get('test', {})
    y_true = test_data.get('y_true')
    y_pred = test_data.get('y_pred')

    if y_true is None or y_pred is None:
        raise ValueError(f"Missing test predictions for {model_name} on {sensor}")

    return np.array(y_true), np.array(y_pred)

def calculate_regime_specific_metrics(sensor: str, models: list = None):
    """
    Calculate regime-specific metrics for given models on a sensor.

    Args:
        sensor: Sensor name (e.g., "AVO_001_PM2.5")
        models: List of model names to compare (default: ["lstm", "transformer", "lstm_transformer"])

    Returns:
        DataFrame with regime-specific metrics for each model
    """
    if models is None:
        models = MODELS

    results = []

    # Get predictions for all models
    predictions_dict = {}
    for model_name in models:
        try:
            y_true, y_pred = get_test_predictions(sensor, model_name)
            predictions_dict[model_name] = {"y_true": y_true, "y_pred": y_pred}
        except Exception as e:
            print(f"Warning: Could not load {model_name} for {sensor}: {e}")
            continue

    if not predictions_dict:
        print(f"No predictions found for {sensor}")
        return pd.DataFrame()

    # Use ground truth from first available model to identify regimes
    first_model = list(predictions_dict.keys())[0]
    y_true = predictions_dict[first_model]["y_true"]

    # Identify regimes
    regime_labels, regime_info = identify_regimes(y_true, n_regimes=3)

    print(f"\n{'='*80}")
    print(f"SENSOR: {sensor}")
    print(f"{'='*80}")
    print("\nRegime Distribution:")
    for regime_id, info in regime_info.items():
        print(f"  {info['label']:10s} (Regime {regime_id}): {info['count']:4d} samples "
              f"({info['percentage']:5.1f}%), Mean PM2.5={info['mean_pm25']:.2f} ± {info['std_pm25']:.2f}")

    # Calculate metrics for each model and each regime
    for model_name, preds in predictions_dict.items():
        y_true = preds["y_true"]
        y_pred = preds["y_pred"]

        # Overall metrics
        overall_metrics = calculate_metrics(y_true, y_pred)
        results.append({
            "sensor": sensor,
            "model": model_name,
            "regime": "Overall",
            "regime_label": "All",
            "n_samples": len(y_true),
            "mean_pm25": float(np.mean(y_true)),
            **overall_metrics
        })

        # Regime-specific metrics
        for regime_id, info in regime_info.items():
            mask = regime_labels == regime_id
            if mask.sum() == 0:
                continue

            regime_metrics = calculate_metrics(y_true[mask], y_pred[mask])
            results.append({
                "sensor": sensor,
                "model": model_name,
                "regime": f"Regime_{regime_id}",
                "regime_label": info["label"],
                "n_samples": info["count"],
                "mean_pm25": info["mean_pm25"],
                **regime_metrics
            })

    return pd.DataFrame(results)

def generate_regime_comparison_table(sensors: list = None, models: list = None):
    """
    Generate comprehensive regime-specific metrics table for all sensors and models.

    Args:
        sensors: List of sensor names (default: all available)
        models: List of model names (default: lstm, transformer, lstm_transformer)
    """
    if sensors is None:
        sensors = SENSORS
    if models is None:
        models = MODELS

    all_results = []

    for sensor in sensors:
        print(f"\n\nProcessing sensor: {sensor}")
        print("="*80)

        try:
            df = calculate_regime_specific_metrics(sensor, models)
            if not df.empty:
                all_results.append(df)

                # Print results for this sensor
                print(f"\n{'Model':<20} {'Regime':<12} {'N':<6} {'R²':<8} {'RMSE':<8} {'MAE':<8}")
                print("-"*80)

                for model in models:
                    model_data = df[df['model'] == model]
                    if model_data.empty:
                        continue

                    for idx, row in model_data.iterrows():
                        regime_str = f"{row['regime_label']}"
                        print(f"{row['model']:<20} {regime_str:<12} {row['n_samples']:<6} "
                              f"{row['r2']:<8.4f} {row['rmse']:<8.4f} {row['mae']:<8.4f}")
                    print()

        except Exception as e:
            print(f"Error processing {sensor}: {e}")
            continue

    if not all_results:
        print("No results generated!")
        return None

    # Combine all results
    final_df = pd.concat(all_results, ignore_index=True)

    # Save to CSV
    output_file = "regime_specific_metrics.csv"
    final_df.to_csv(output_file, index=False)
    print(f"\n{'='*80}")
    print(f"Results saved to {output_file}")
    print(f"{'='*80}")

    # Generate summary statistics
    print("\n\nSUMMARY: Average Performance by Model and Regime")
    print("="*80)

    summary = final_df.groupby(['model', 'regime_label']).agg({
        'r2': 'mean',
        'rmse': 'mean',
        'mae': 'mean',
        'n_samples': 'sum'
    }).reset_index()

    print(summary.to_string(index=False))

    # Save summary
    summary_file = "regime_specific_metrics_summary.csv"
    summary.to_csv(summary_file, index=False)
    print(f"\nSummary saved to {summary_file}")

    return final_df

def main():
    print("="*80)
    print("REGIME-SPECIFIC METRICS ANALYSIS")
    print("Models: LSTM, Transformer, Hybrid LSTM+Transformer")
    print("="*80)

    # Generate comprehensive comparison
    df = generate_regime_comparison_table(
        sensors=SENSORS,
        models=MODELS
    )

    if df is not None:
        print("\n✓ Analysis complete!")
        print("\nGenerated files:")
        print("  - regime_specific_metrics.csv (detailed results)")
        print("  - regime_specific_metrics_summary.csv (summary by regime)")
    else:
        print("\n✗ Analysis failed - no data available")
        sys.exit(1)

if __name__ == "__main__":
    main()
