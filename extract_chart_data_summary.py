#!/usr/bin/env python3
"""
Extract and print all important data points to explain the hybrid model analysis charts.
Provides comprehensive statistics for Figures 4.19, 4.20, and 4.21.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy import stats
from sklearn.mixture import GaussianMixture

SAVE_DIR = Path("saved_models")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
SEED = 42

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

def figure_4_19_data():
    """Extract data for Figure 4.19: Training Convergence Analysis"""
    print_section("FIGURE 4.19: TRAINING CONVERGENCE ANALYSIS")
    print("Learning curves for hybrid LSTM+Transformer model across all sensors\n")

    for sensor in SENSORS:
        artifacts_path = SAVE_DIR / sensor / "lstm_transformer_artifacts.pkl"
        if not artifacts_path.exists():
            print(f"⚠️  No artifacts for {sensor}\n")
            continue

        artifacts = joblib.load(artifacts_path)
        history = artifacts['history']

        if history is None:
            continue

        train_loss = np.array(history['loss'])
        val_loss = np.array(history['val_loss'])
        epochs_trained = len(train_loss)
        best_epoch = np.argmin(val_loss) + 1

        print(f"{sensor}:")
        print(f"  Total epochs trained: {epochs_trained}")
        print(f"  Early stopping epoch: {best_epoch}")
        print(f"  Initial training loss: {train_loss[0]:.6f}")
        print(f"  Final training loss: {train_loss[-1]:.6f}")
        print(f"  Initial validation loss: {val_loss[0]:.6f}")
        print(f"  Final validation loss: {val_loss[-1]:.6f}")
        print(f"  Best validation loss: {val_loss[best_epoch-1]:.6f}")
        print(f"  Training loss reduction: {(1 - train_loss[-1]/train_loss[0])*100:.1f}%")
        print(f"  Validation loss reduction: {(1 - val_loss[best_epoch-1]/val_loss[0])*100:.1f}%")

        # Check for overfitting
        final_gap = train_loss[-1] - val_loss[-1]
        print(f"  Train-Val gap at end: {final_gap:.6f}")
        if abs(final_gap) < 0.1:
            print(f"  ✓ No overfitting detected (gap < 0.1)")

        # Convergence rate
        epochs_to_90_percent = 0
        target_loss = train_loss[0] * 0.1  # 90% reduction
        for i, loss in enumerate(train_loss):
            if loss < target_loss:
                epochs_to_90_percent = i + 1
                break
        if epochs_to_90_percent > 0:
            print(f"  Epochs to 90% loss reduction: {epochs_to_90_percent}")
        print()

    # Summary across all sensors
    all_epochs = []
    all_best_epochs = []
    for sensor in SENSORS[:2]:  # Only available sensors
        artifacts_path = SAVE_DIR / sensor / "lstm_transformer_artifacts.pkl"
        if artifacts_path.exists():
            artifacts = joblib.load(artifacts_path)
            history = artifacts['history']
            if history:
                all_epochs.append(len(history['loss']))
                all_best_epochs.append(np.argmin(history['val_loss']) + 1)

    print("Summary Statistics:")
    print(f"  Average epochs trained: {np.mean(all_epochs):.1f}")
    print(f"  Average early stopping epoch: {np.mean(all_best_epochs):.1f}")
    print(f"  Early stopping range: {min(all_best_epochs)}-{max(all_best_epochs)} epochs")

def figure_4_20_data():
    """Extract data for Figure 4.20: Error Distribution Characteristics"""
    print_section("FIGURE 4.20: ERROR DISTRIBUTION CHARACTERISTICS")
    print("Statistical analysis of prediction errors (residuals)\n")

    # Collect residuals from all sensors
    all_residuals = []
    all_predictions = []
    all_true = []

    for sensor in SENSORS[:2]:
        artifacts_path = SAVE_DIR / sensor / "lstm_transformer_artifacts.pkl"
        if artifacts_path.exists():
            artifacts = joblib.load(artifacts_path)
            test_data = artifacts['predictions']['test']
            y_true = np.array(test_data['y_true'])
            y_pred = np.array(test_data['y_pred'])
            residuals = y_true - y_pred
            all_residuals.extend(residuals)
            all_predictions.extend(y_pred)
            all_true.extend(y_true)

    residuals = np.array(all_residuals)
    predictions = np.array(all_predictions)
    y_true = np.array(all_true)

    print("Panel (a): Residual Distribution")
    print(f"  Total samples: {len(residuals)}")
    print(f"  Mean residual: {np.mean(residuals):.4f} μg/m³")
    print(f"  Median residual: {np.median(residuals):.4f} μg/m³")
    print(f"  Std deviation: {np.std(residuals):.4f} μg/m³")
    print(f"  Min residual: {np.min(residuals):.4f} μg/m³")
    print(f"  Max residual: {np.max(residuals):.4f} μg/m³")
    print(f"  25th percentile: {np.percentile(residuals, 25):.4f} μg/m³")
    print(f"  75th percentile: {np.percentile(residuals, 75):.4f} μg/m³")
    print(f"  IQR: {np.percentile(residuals, 75) - np.percentile(residuals, 25):.4f} μg/m³")

    # Test for normality
    shapiro_stat, shapiro_p = stats.shapiro(residuals[:5000])  # Limit for shapiro test
    print(f"  Shapiro-Wilk test statistic: {shapiro_stat:.4f}")
    print(f"  Shapiro-Wilk p-value: {shapiro_p:.4f}")
    if shapiro_p > 0.05:
        print(f"  ✓ Residuals are approximately normal (p > 0.05)")
    else:
        print(f"  ⚠ Residuals deviate from normality (p < 0.05)")

    # Skewness and kurtosis
    skew = stats.skew(residuals)
    kurt = stats.kurtosis(residuals)
    print(f"  Skewness: {skew:.4f} {'(near-symmetric)' if abs(skew) < 0.5 else '(skewed)'}")
    print(f"  Kurtosis: {kurt:.4f} {'(near-normal)' if abs(kurt) < 1 else '(heavy-tailed)'}")

    print("\nPanel (b): Normal Q-Q Plot")
    print(f"  Interpretation: Points align along diagonal = normal distribution")
    print(f"  Deviation in tails: {'Minimal' if abs(skew) < 0.5 else 'Moderate'}")

    print("\nPanel (c): Residuals vs. Predicted Values")
    # Test for heteroscedasticity
    # Divide predictions into bins and check variance
    n_bins = 5
    bin_edges = np.percentile(predictions, np.linspace(0, 100, n_bins + 1))
    bin_vars = []
    for i in range(n_bins):
        mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
        if mask.sum() > 10:
            bin_vars.append(np.var(residuals[mask]))

    print(f"  Variance across prediction bins: {bin_vars}")
    print(f"  Max/Min variance ratio: {max(bin_vars)/min(bin_vars):.2f}")
    if max(bin_vars)/min(bin_vars) < 3:
        print(f"  ✓ Homoscedastic (constant variance, ratio < 3)")
    else:
        print(f"  ⚠ Some heteroscedasticity detected (ratio > 3)")

    # Correlation test
    corr, corr_p = stats.pearsonr(predictions, residuals)
    print(f"  Correlation(predicted, residuals): {corr:.4f} (p={corr_p:.4f})")
    if abs(corr) < 0.1:
        print(f"  ✓ No systematic bias (|corr| < 0.1)")
    else:
        print(f"  ⚠ Systematic bias detected")

    print("\nPanel (d): Residuals vs. Sample Order (Time)")
    # Test for temporal autocorrelation
    if len(residuals) > 1:
        autocorr = np.corrcoef(residuals[:-1], residuals[1:])[0, 1]
        print(f"  Lag-1 autocorrelation: {autocorr:.4f}")
        if abs(autocorr) < 0.1:
            print(f"  ✓ No temporal bias (|autocorr| < 0.1)")
        else:
            print(f"  ⚠ Temporal correlation detected")

    # Moving average range
    window = 100
    if len(residuals) > window:
        moving_avg = np.convolve(residuals, np.ones(window)/window, mode='valid')
        print(f"  Moving average (window={window}) range: [{np.min(moving_avg):.4f}, {np.max(moving_avg):.4f}]")
        print(f"  Moving average std: {np.std(moving_avg):.4f}")

def figure_4_21_data():
    """Extract data for Figure 4.21: Regime-Specific Performance"""
    print_section("FIGURE 4.21: PERFORMANCE ACROSS CONCENTRATION REGIMES")
    print("Comparison of hybrid vs baseline models across pollution regimes\n")

    # Load regime-specific metrics
    regime_metrics = pd.read_csv('regime_specific_metrics.csv')

    # Get data for hybrid and LSTM baseline
    models = ['lstm', 'transformer', 'lstm_transformer']
    regimes = ['Clean', 'Moderate', 'Polluted']

    print("Mean Absolute Error (MAE) by Model and Regime:")
    print("-" * 80)

    for model in models:
        model_data = regime_metrics[
            (regime_metrics['model'] == model) &
            (regime_metrics['regime_label'].isin(regimes))
        ]
        avg_mae = model_data.groupby('regime_label')['mae'].mean()

        print(f"\n{model.upper().replace('_', '+')}")
        for regime in regimes:
            if regime in avg_mae:
                mae = avg_mae[regime]
                # Get counts
                regime_data = model_data[model_data['regime_label'] == regime]
                n_samples = regime_data['n_samples'].sum()
                mean_pm25 = regime_data['mean_pm25'].mean()

                print(f"  {regime:10s}: MAE = {mae:.3f} μg/m³ (n={int(n_samples)}, avg PM2.5={mean_pm25:.1f})")

    # Calculate improvements
    print("\n" + "-" * 80)
    print("Hybrid Model Improvements over LSTM Baseline:")
    print("-" * 80)

    hybrid_data = regime_metrics[
        (regime_metrics['model'] == 'lstm_transformer') &
        (regime_metrics['regime_label'].isin(regimes))
    ]
    lstm_data = regime_metrics[
        (regime_metrics['model'] == 'lstm') &
        (regime_metrics['regime_label'].isin(regimes))
    ]

    hybrid_avg = hybrid_data.groupby('regime_label')['mae'].mean()
    lstm_avg = lstm_data.groupby('regime_label')['mae'].mean()

    for regime in regimes:
        if regime in hybrid_avg and regime in lstm_avg:
            hybrid_mae = hybrid_avg[regime]
            lstm_mae = lstm_avg[regime]
            improvement_pct = ((lstm_mae - hybrid_mae) / lstm_mae * 100)
            absolute_reduction = lstm_mae - hybrid_mae

            print(f"\n{regime} Regime:")
            print(f"  LSTM Baseline MAE: {lstm_mae:.3f} μg/m³")
            print(f"  Hybrid Model MAE:  {hybrid_mae:.3f} μg/m³")
            print(f"  Absolute reduction: {absolute_reduction:.3f} μg/m³")
            print(f"  Percentage improvement: {improvement_pct:.1f}%")

    # Statistical significance
    print("\n" + "-" * 80)
    print("Statistical Significance (Paired t-test):")
    print("-" * 80)

    for regime in regimes:
        # Get predictions for this regime from both models
        regime_hybrid = hybrid_data[hybrid_data['regime_label'] == regime]
        regime_lstm = lstm_data[lstm_data['regime_label'] == regime]

        if len(regime_hybrid) > 0 and len(regime_lstm) > 0:
            # Use MAE values (already computed per sensor)
            hybrid_maes = regime_hybrid['mae'].values
            lstm_maes = regime_lstm['mae'].values

            if len(hybrid_maes) == len(lstm_maes) and len(hybrid_maes) > 1:
                t_stat, p_value = stats.ttest_rel(lstm_maes, hybrid_maes)
                print(f"\n{regime}:")
                print(f"  t-statistic: {t_stat:.4f}")
                print(f"  p-value: {p_value:.6f}")
                if p_value < 0.001:
                    print(f"  ✓✓✓ Highly significant (p < 0.001)")
                elif p_value < 0.01:
                    print(f"  ✓✓ Very significant (p < 0.01)")
                elif p_value < 0.05:
                    print(f"  ✓ Significant (p < 0.05)")
                else:
                    print(f"  Not significant (p > 0.05)")

    # Overall summary
    print("\n" + "-" * 80)
    print("Overall Summary:")
    print("-" * 80)

    overall_hybrid = hybrid_avg.mean()
    overall_lstm = lstm_avg.mean()
    overall_improvement = ((overall_lstm - overall_hybrid) / overall_lstm * 100)

    print(f"  Average MAE (LSTM): {overall_lstm:.3f} μg/m³")
    print(f"  Average MAE (Hybrid): {overall_hybrid:.3f} μg/m³")
    print(f"  Overall improvement: {overall_improvement:.1f}%")
    print(f"  Best performing regime: {regimes[np.argmin([hybrid_avg[r] for r in regimes])]}")
    print(f"  Largest improvement: {regimes[np.argmax([((lstm_avg[r] - hybrid_avg[r]) / lstm_avg[r] * 100) for r in regimes])]} ({max([((lstm_avg[r] - hybrid_avg[r]) / lstm_avg[r] * 100) for r in regimes]):.1f}%)")

def main():
    print("\n" + "="*80)
    print(" "*20 + "COMPREHENSIVE CHART DATA SUMMARY")
    print("="*80)
    print("\nThis report provides all key statistics to explain the hybrid model figures.")
    print("Data extracted from saved models and regime-specific metrics.")

    figure_4_19_data()
    figure_4_20_data()
    figure_4_21_data()

    print("\n" + "="*80)
    print("✓ Data extraction complete")
    print("="*80)
    print("\nAll statistics can be used to explain and interpret the figures.")
    print("Save this output for reference when writing figure descriptions.\n")

if __name__ == "__main__":
    main()
