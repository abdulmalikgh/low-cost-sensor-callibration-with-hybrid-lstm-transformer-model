"""
Run paired t-tests comparing lstm_transformer (hybrid) against baseline models.
Traditional ML: mlr, rf, svm, xgboost
Deep Learning: lstm, transformer
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import joblib
import keras

# Configuration
SAVE_DIR = Path("saved_models")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
TRADITIONAL_ML = ["mlr", "rf", "svm", "xgboost"]
DEEP_LEARNING = ["lstm", "transformer"]
HYBRID_MODEL = "lstm_transformer"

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
    """Load saved artifacts (predictions, scalers, etc.)"""
    sensor_dir = SAVE_DIR / sensor
    artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
    if artifacts_path.exists():
        return joblib.load(artifacts_path)
    return None

def get_predictions(sensor: str, model_name: str):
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

def run_paired_ttest(sensor: str, baseline_model: str, hybrid_model: str):
    """Run paired t-test comparing baseline vs hybrid model"""
    try:
        y_true_baseline, y_pred_baseline = get_predictions(sensor, baseline_model)
        y_true_hybrid, y_pred_hybrid = get_predictions(sensor, hybrid_model)

        # Ensure same ground truth
        if not np.array_equal(y_true_baseline, y_true_hybrid):
            print(f"Warning: Ground truth mismatch for {sensor}")

        # Calculate absolute errors
        abs_error_baseline = np.abs(y_true_baseline - y_pred_baseline)
        abs_error_hybrid = np.abs(y_true_hybrid - y_pred_hybrid)

        # Paired t-test
        t_stat, p_value = ttest_rel(abs_error_baseline, abs_error_hybrid)

        # Calculate metrics
        mae_baseline = np.mean(abs_error_baseline)
        mae_hybrid = np.mean(abs_error_hybrid)
        mae_improvement = mae_baseline - mae_hybrid
        mae_improvement_pct = (mae_improvement / mae_baseline) * 100

        return {
            'sensor': sensor,
            'baseline_model': baseline_model,
            'hybrid_model': hybrid_model,
            't_statistic': t_stat,
            'p_value': p_value,
            'mae_baseline': mae_baseline,
            'mae_hybrid': mae_hybrid,
            'mae_improvement': mae_improvement,
            'mae_improvement_pct': mae_improvement_pct,
            'significant_001': p_value < 0.001,
            'significant_01': p_value < 0.01,
            'significant_05': p_value < 0.05
        }
    except Exception as e:
        print(f"Error processing {sensor} - {baseline_model}: {e}")
        return None

def main():
    print("=" * 80)
    print("STATISTICAL COMPARISON: LSTM_TRANSFORMER vs BASELINE MODELS")
    print("=" * 80)

    results = []

    # Test against Traditional ML models
    print("\n" + "=" * 80)
    print("TRADITIONAL ML MODELS (Target: p < 0.001)")
    print("=" * 80)
    for baseline in TRADITIONAL_ML:
        print(f"\n--- Comparing {HYBRID_MODEL} vs {baseline} ---")
        for sensor in SENSORS:
            result = run_paired_ttest(sensor, baseline, HYBRID_MODEL)
            if result:
                results.append(result)
                sig = "***" if result['p_value'] < 0.001 else "**" if result['p_value'] < 0.01 else "*" if result['p_value'] < 0.05 else "ns"
                print(f"{sensor}:")
                print(f"  MAE: {result['mae_baseline']:.4f} → {result['mae_hybrid']:.4f} "
                      f"(Δ={result['mae_improvement']:.4f}, {result['mae_improvement_pct']:.2f}%)")
                print(f"  t={result['t_statistic']:.4f}, p={result['p_value']:.6f} {sig}")

    # Test against Deep Learning models
    print("\n" + "=" * 80)
    print("DEEP LEARNING MODELS (Target: p < 0.01)")
    print("=" * 80)
    for baseline in DEEP_LEARNING:
        print(f"\n--- Comparing {HYBRID_MODEL} vs {baseline} ---")
        for sensor in SENSORS:
            result = run_paired_ttest(sensor, baseline, HYBRID_MODEL)
            if result:
                results.append(result)
                sig = "***" if result['p_value'] < 0.001 else "**" if result['p_value'] < 0.01 else "*" if result['p_value'] < 0.05 else "ns"
                print(f"{sensor}:")
                print(f"  MAE: {result['mae_baseline']:.4f} → {result['mae_hybrid']:.4f} "
                      f"(Δ={result['mae_improvement']:.4f}, {result['mae_improvement_pct']:.2f}%)")
                print(f"  t={result['t_statistic']:.4f}, p={result['p_value']:.6f} {sig}")

    # Summary table
    if results:
        df = pd.DataFrame(results)

        print("\n" + "=" * 80)
        print("SUMMARY TABLE")
        print("=" * 80)
        print(df[['sensor', 'baseline_model', 'p_value', 'mae_improvement_pct',
                  'significant_001', 'significant_01']].to_string(index=False))

        # Save to CSV
        output_file = "statistical_test_results.csv"
        df.to_csv(output_file, index=False)
        print(f"\n✓ Results saved to {output_file}")

        # Overall summary
        print("\n" + "=" * 80)
        print("OVERALL SUMMARY")
        print("=" * 80)

        trad_ml_results = df[df['baseline_model'].isin(TRADITIONAL_ML)]
        dl_results = df[df['baseline_model'].isin(DEEP_LEARNING)]

        print("\nTraditional ML comparisons:")
        print(f"  Total tests: {len(trad_ml_results)}")
        print(f"  Significant at p < 0.001: {trad_ml_results['significant_001'].sum()} ({trad_ml_results['significant_001'].mean()*100:.1f}%)")
        print(f"  Significant at p < 0.01:  {trad_ml_results['significant_01'].sum()} ({trad_ml_results['significant_01'].mean()*100:.1f}%)")
        print(f"  Mean MAE improvement: {trad_ml_results['mae_improvement_pct'].mean():.2f}%")

        print("\nDeep Learning comparisons:")
        print(f"  Total tests: {len(dl_results)}")
        print(f"  Significant at p < 0.001: {dl_results['significant_001'].sum()} ({dl_results['significant_001'].mean()*100:.1f}%)")
        print(f"  Significant at p < 0.01:  {dl_results['significant_01'].sum()} ({dl_results['significant_01'].mean()*100:.1f}%)")
        print(f"  Mean MAE improvement: {dl_results['mae_improvement_pct'].mean():.2f}%")

if __name__ == "__main__":
    main()
