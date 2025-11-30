#!/usr/bin/env python3
"""
Generate analysis figures for hybrid LSTM+Transformer model:
- Figure 4.19: Training Convergence (Learning Curves)
- Figure 4.20: Error Distribution Analysis
- Figure 4.21: Regime-Specific Performance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from scipy import stats

from typing import List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import savgol_filter
import joblib

# Set Times New Roman font globally
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

SAVE_DIR = Path("saved_models")
SENSORS = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

def figure_4_19_learning_curves():
    """
    Figure 4.19: Hybrid Model Learning Curves
    Three-panel figure showing training and validation loss curves with early stopping points.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    panel_labels = ['(a)', '(b)', '(c)']

    for idx, sensor in enumerate(SENSORS):
        ax = axes[idx]

        # Load artifacts
        artifacts_path = SAVE_DIR / sensor / "lstm_transformer_artifacts.pkl"
        if not artifacts_path.exists():
            print(f"⚠️  No artifacts for {sensor}")
            continue

        artifacts = joblib.load(artifacts_path)
        history = artifacts['history']

        if history is None:
            continue

        epochs = range(1, len(history['loss']) + 1)
        train_loss = history['loss']
        val_loss = history['val_loss']

        # Plot training and validation curves
        ax.plot(epochs, train_loss, '-', linewidth=2, label='Training', color='#2E86AB')
        ax.plot(epochs, val_loss, '--', linewidth=2, label='Validation', color='#A23B72')

        # Mark early stopping point (best validation loss)
        best_epoch = np.argmin(val_loss) + 1
        ax.plot(best_epoch, val_loss[best_epoch-1], 'r*', markersize=12,
                label=f'Early Stop (Epoch {best_epoch})', zorder=5)

        # Formatting
        ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss (log scale)')
        ax.grid(True, alpha=0.3, linewidth=0.5)

        # Sensor label
        sensor_label = sensor.replace('_', ' ')
        ax.text(0.5, 1.02, sensor_label, transform=ax.transAxes,
                fontsize=11, fontweight='bold', ha='center')

        # Panel label
        ax.text(0.02, 0.98, panel_labels[idx], transform=ax.transAxes,
                fontsize=12, fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         edgecolor='black', alpha=0.9))

        # Legend only on first panel
        if idx == 0:
            ax.legend(loc='upper right', framealpha=0.95, fontsize=9)

    plt.tight_layout()
    plt.savefig('figure_4_19_hybrid_learning_curves.png', dpi=300, bbox_inches='tight')
    print("✓ Saved Figure 4.19: Hybrid Model Learning Curves")
    plt.close()

# def figure_4_20_error_analysis():
#     """
#     Figure 4.20: Hybrid Model Error Analysis
#     Four-panel analysis: (A) residual histogram, (B) Q-Q plot,
#     (C) residuals vs predicted, (D) residuals vs time.
#     """
#     fig, axes = plt.subplots(2, 2, figsize=(12, 10))
#     axes = axes.flatten()

#     panel_labels = ['(a)', '(b)', '(c)', '(d)']
#     titles = [
#         'Residual Distribution',
#         'Normal Q-Q Plot',
#         'Residuals vs. Predicted Values',
#         'Residuals vs. Sample Order'
#     ]

#     # Collect residuals from all sensors
#     all_residuals = []
#     all_predictions = []

#     for sensor in SENSORS:  # Use AVO_001 and AVO_002
#         artifacts_path = SAVE_DIR / sensor / "lstm_transformer_artifacts.pkl"
#         if artifacts_path.exists():
#             artifacts = joblib.load(artifacts_path)
#             test_data = artifacts['predictions']['test']
#             y_true = test_data['y_true']
#             y_pred = test_data['y_pred']
#             residuals = y_true - y_pred
#             all_residuals.extend(residuals)
#             all_predictions.extend(y_pred)

#     residuals = np.array(all_residuals)
#     predictions = np.array(all_predictions)

#     # (A) Histogram of residuals
#     ax = axes[0]
#     ax.hist(residuals, bins=50, density=True, alpha=0.7, color='#2E86AB', edgecolor='black')

#     # Overlay normal distribution
#     mu, sigma = residuals.mean(), residuals.std()
#     x = np.linspace(residuals.min(), residuals.max(), 100)
#     ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2,
#             label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})')

#     ax.set_xlabel('Residual (μg/m³)')
#     ax.set_ylabel('Density')
#     ax.legend(loc='upper right', fontsize=9)
#     ax.grid(True, alpha=0.3)
#     ax.text(0.02, 0.98, panel_labels[0], transform=ax.transAxes,
#             fontsize=12, fontweight='bold', va='top', ha='left',
#             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
#                      edgecolor='black', alpha=0.9))

#     # (B) Q-Q plot
#     ax = axes[1]
#     stats.probplot(residuals, dist="norm", plot=ax)
#     ax.get_lines()[0].set_color('#2E86AB')
#     ax.get_lines()[0].set_marker('o')
#     ax.get_lines()[0].set_markersize(4)
#     ax.get_lines()[0].set_alpha(0.6)
#     ax.get_lines()[1].set_color('red')
#     ax.get_lines()[1].set_linewidth(2)
#     ax.set_xlabel('Theoretical Quantiles')
#     ax.set_ylabel('Sample Quantiles')
#     ax.grid(True, alpha=0.3)
#     ax.text(0.02, 0.98, panel_labels[1], transform=ax.transAxes,
#             fontsize=12, fontweight='bold', va='top', ha='left',
#             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
#                      edgecolor='black', alpha=0.9))

#     # (C) Residuals vs. Predicted
#     ax = axes[2]
#     ax.scatter(predictions, residuals, alpha=0.5, s=20, color='#2E86AB', edgecolors='none')
#     ax.axhline(y=0, color='red', linestyle='--', linewidth=2)

#     # Add LOWESS trend line
#     from scipy.signal import savgol_filter
#     sorted_indices = np.argsort(predictions)
#     sorted_pred = predictions[sorted_indices]
#     sorted_res = residuals[sorted_indices]
#     # Smooth with Savitzky-Golay filter
#     if len(sorted_res) > 51:
#         smoothed = savgol_filter(sorted_res, 51, 3)
#         ax.plot(sorted_pred, smoothed, 'orange', linewidth=2, label='Trend')

#     ax.set_xlabel('Predicted PM2.5 (μg/m³)')
#     ax.set_ylabel('Residual (μg/m³)')
#     ax.legend(loc='upper right', fontsize=9)
#     ax.grid(True, alpha=0.3)
#     ax.text(0.02, 0.98, panel_labels[2], transform=ax.transAxes,
#             fontsize=12, fontweight='bold', va='top', ha='left',
#             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
#                      edgecolor='black', alpha=0.9))

#     # (D) Residuals vs. Sample Order (Time)
#     ax = axes[3]
#     sample_order = np.arange(len(residuals))
#     ax.scatter(sample_order, residuals, alpha=0.5, s=20, color='#2E86AB', edgecolors='none')
#     ax.axhline(y=0, color='red', linestyle='--', linewidth=2)

#     # Add moving average
#     window = 100
#     if len(residuals) > window:
#         moving_avg = np.convolve(residuals, np.ones(window)/window, mode='valid')
#         ax.plot(np.arange(window-1, len(residuals)), moving_avg,
#                 'orange', linewidth=2, label=f'{window}-point MA')

#     ax.set_xlabel('Sample Order')
#     ax.set_ylabel('Residual (μg/m³)')
#     ax.legend(loc='upper right', fontsize=9)
#     ax.grid(True, alpha=0.3)
#     ax.text(0.02, 0.98, panel_labels[3], transform=ax.transAxes,
#             fontsize=12, fontweight='bold', va='top', ha='left',
#             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
#                      edgecolor='black', alpha=0.9))

#     plt.tight_layout()
#     plt.savefig('figure_4_20_hybrid_error_analysis.png', dpi=300, bbox_inches='tight')
#     print("✓ Saved Figure 4.20: Hybrid Model Error Analysis")
#     plt.close()
SENSOR_ID: str = "AVO_001_PM2.5"

def figure_4_20_error_analysis() -> None:
    """
    Figure 4.20: Hybrid Model Error Analysis for AVO_001_PM2.5
    Four-panel analysis: (A) residual histogram, (B) Q–Q plot,
    (C) residuals vs predicted, (D) residuals vs time.
    """
    artifacts_path: Path = SAVE_DIR / SENSOR_ID / "lstm_transformer_artifacts.pkl"
    if not artifacts_path.exists():
        raise FileNotFoundError(f"Missing artifacts for {SENSOR_ID}: {artifacts_path}")

    artifacts = joblib.load(artifacts_path)
    test_data = artifacts["predictions"]["test"]
    y_true: np.ndarray = np.array(test_data["y_true"], dtype=float)
    y_pred: np.ndarray = np.array(test_data["y_pred"], dtype=float)
    residuals: np.ndarray = y_true - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    panel_labels: List[str] = ["(a)", "(b)", "(c)", "(d)"]
    titles: List[str] = [
        "Residual Distribution",
        "Normal Q–Q Plot",
        "Residuals vs. Predicted Values",
        "Residuals vs. Sample Order",
    ]

    # (A) Residual Histogram
    ax = axes[0]
    mu, sigma = residuals.mean(), residuals.std()
    ax.hist(residuals, bins=50, density=True, alpha=0.7, color="#2E86AB", edgecolor="black")
    x = np.linspace(residuals.min(), residuals.max(), 100)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), "r-", linewidth=2,
            label=f"Normal(μ={mu:.2f}, σ={sigma:.2f})")
    ax.set_xlabel("Residual (μg/m³)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.98, panel_labels[0], transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="black", alpha=0.9))

    # (B) Q–Q Plot
    ax = axes[1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("")
    ax.get_lines()[0].set_color("#2E86AB")
    ax.get_lines()[0].set_marker("o")
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[0].set_alpha(0.6)
    ax.get_lines()[1].set_color("red")
    ax.get_lines()[1].set_linewidth(2)
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.98, panel_labels[1], transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="black", alpha=0.9))

    # (C) Residuals vs Predicted
    ax = axes[2]
    ax.scatter(y_pred, residuals, alpha=0.5, s=20, color="#2E86AB", edgecolors="none")
    ax.axhline(y=0, color="red", linestyle="--", linewidth=2)
    sorted_indices = np.argsort(y_pred)
    sorted_pred = y_pred[sorted_indices]
    sorted_res = residuals[sorted_indices]
    if len(sorted_res) > 51:
        smoothed = savgol_filter(sorted_res, 51, 3)
        ax.plot(sorted_pred, smoothed, "orange", linewidth=2, label="Trend")
    ax.set_xlabel("Predicted PM2.5 (μg/m³)")
    ax.set_ylabel("Residual (μg/m³)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.98, panel_labels[2], transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="black", alpha=0.9))

    # (D) Residuals vs Time
    ax = axes[3]
    sample_order = np.arange(len(residuals))
    ax.scatter(sample_order, residuals, alpha=0.5, s=20, color="#2E86AB", edgecolors="none")
    ax.axhline(y=0, color="red", linestyle="--", linewidth=2)
    window = 100
    if len(residuals) > window:
        moving_avg = np.convolve(residuals, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window - 1, len(residuals)), moving_avg, "orange", linewidth=2,
                label=f"{window}-point MA")
    ax.set_xlabel("Time (Hours)")
    ax.set_ylabel("Residual (μg/m³)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.98, panel_labels[3], transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="black", alpha=0.9))

    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    output_path = Path("figure_4_20_hybrid_error_analysis_AVO_001.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Saved Figure 4.20: Hybrid Model Error Analysis for {SENSOR_ID} → {output_path}")
    plt.close()


# def figure_4_21_regime_performance():
#     """
#     Figure 4.21: Regime-Specific Performance Analysis
#     Bar chart comparing hybrid vs baseline MAE across Clean, Moderate, and Polluted regimes.
#     """
#     # Load regime-specific metrics
#     regime_metrics = pd.read_csv('regime_specific_metrics.csv')

#     # Filter for relevant models
#     hybrid_data = regime_metrics[
#         (regime_metrics['model'] == 'lstm_transformer') &
#         (regime_metrics['regime_label'].isin(['Clean', 'Moderate', 'Polluted']))
#     ]

#     lstm_data = regime_metrics[
#         (regime_metrics['model'] == 'lstm') &
#         (regime_metrics['regime_label'].isin(['Clean', 'Moderate', 'Polluted']))
#     ]

#     # Average across sensors
#     hybrid_avg = hybrid_data.groupby('regime_label')['mae'].mean()
#     lstm_avg = lstm_data.groupby('regime_label')['mae'].mean()

#     # Calculate improvement percentage
#     improvement = ((lstm_avg - hybrid_avg) / lstm_avg * 100)

#     # Create figure
#     fig, ax = plt.subplots(figsize=(10, 6))

#     regimes = ['Clean', 'Moderate', 'Polluted']
#     x = np.arange(len(regimes))
#     width = 0.35

#     # Bar charts
#     bars1 = ax.bar(x - width/2, [lstm_avg[r] for r in regimes], width,
#                    label='LSTM Baseline', color='#A23B72', alpha=0.8, edgecolor='black')
#     bars2 = ax.bar(x + width/2, [hybrid_avg[r] for r in regimes], width,
#                    label='Hybrid Model', color='#2E86AB', alpha=0.8, edgecolor='black')

#     # Add value labels on bars
#     for bars in [bars1, bars2]:
#         for bar in bars:
#             height = bar.get_height()
#             ax.text(bar.get_x() + bar.get_width()/2., height,
#                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)

#     # Add improvement percentages
#     for i, regime in enumerate(regimes):
#         imp = improvement[regime]
#         y_pos = max(lstm_avg[regime], hybrid_avg[regime]) + 0.3
#         ax.text(i, y_pos, f'{imp:.1f}% ↓', ha='center', fontsize=10,
#                fontweight='bold', color='green')

#     # Formatting
#     ax.set_xlabel('Pollution Regime')
#     ax.set_ylabel('Mean Absolute Error (μg/m³)')
#     ax.set_xticks(x)
#     ax.set_xticklabels(regimes)
#     ax.legend(loc='upper left', framealpha=0.95, fontsize=10)
#     ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

#     # Set y-axis to start at 0
#     ax.set_ylim(bottom=0)

#     plt.tight_layout()
#     plt.savefig('figure_4_21_regime_performance.png', dpi=300, bbox_inches='tight')
#     print("✓ Saved Figure 4.21: Regime-Specific Performance Analysis")
#     plt.close()

# def figure_4_21_regime_performance():
#     """
#     Figure 4.21: Regime-Specific Performance Analysis
#     Bar chart comparing hybrid vs baseline MAE across Clean, Moderate, and Polluted regimes
#     for all sensors (AVO_001, AVO_002, AVO_003).
#     """
#     regime_metrics = pd.read_csv('regime_specific_metrics.csv')

#     sensors = ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']
#     regimes = ['Clean', 'Moderate', 'Polluted']

#     # Filter to keep only relevant models, sensors, and regimes
#     filtered = regime_metrics[
#         (regime_metrics['sensor'].isin(sensors)) &
#         (regime_metrics['model'].isin(['rf', 'mlr', 'svm', 'sgboost', 'lstm', 'transformer', 'lstm_transformer'])) &
#         (regime_metrics['regime_label'].isin(regimes))
#     ]

#     # Compute average MAE across sensors per regime and model
#     avg_mae = (
#         filtered.groupby(['model', 'regime_label'])['mae']
#         .mean()
#         .unstack('model')
#         .reindex(regimes)
#     )

#     # Ensure both models are present
#     if 'lstm' not in avg_mae or 'lstm_transformer' not in avg_mae:
#         raise ValueError("Both LSTM and Hybrid model results are required in the dataset.")

#     # Compute improvement percentage (lower is better for MAE)
#     improvement = ((avg_mae['lstm'] - avg_mae['lstm_transformer']) / avg_mae['lstm']) * 100

#     # Plot configuration
#     fig, ax = plt.subplots(figsize=(10, 6))
#     x = np.arange(len(regimes))
#     width = 0.35

#     # Bars
#     bars1 = ax.bar(
#         x - width/2,
#         avg_mae['lstm'],
#         width,
#         label='LSTM Baseline',
#         color='#A23B72',
#         alpha=0.85,
#         edgecolor='black'
#     )
#     bars2 = ax.bar(
#         x + width/2,
#         avg_mae['lstm_transformer'],
#         width,
#         label='Hybrid Model',
#         color='#2E86AB',
#         alpha=0.85,
#         edgecolor='black'
#     )

#     # Add value labels
#     for bars in [bars1, bars2]:
#         for bar in bars:
#             height = bar.get_height()
#             ax.text(
#                 bar.get_x() + bar.get_width()/2,
#                 height + 0.05,
#                 f'{height:.2f}',
#                 ha='center',
#                 va='bottom',
#                 fontsize=9
#             )

#     # Add improvement annotations
#     for i, regime in enumerate(regimes):
#         y_pos = max(avg_mae.loc[regime, 'lstm'], avg_mae.loc[regime, 'lstm_transformer']) + 0.4
#         ax.text(
#             i,
#             y_pos,
#             f'{improvement[regime]:.1f}% ↓',
#             ha='center',
#             va='bottom',
#             fontsize=10,
#             fontweight='bold',
#             color='green'
#         )

#     # Axis labels and formatting
#     ax.set_xlabel('Pollution Regime')
#     ax.set_ylabel('Mean Absolute Error (μg/m³)')
#     #ax.set_title('Figure 4.21: Regime-Specific Performance Analysis (All Sensors)')
#     ax.set_xticks(x)
#     ax.set_xticklabels(regimes)
#     ax.legend(loc='upper left', framealpha=0.95, fontsize=10)
#     ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
#     ax.set_ylim(bottom=0)

#     plt.tight_layout()
#     plt.savefig('figure_4_21_regime_performance_all_sensors.png', dpi=300, bbox_inches='tight')
#     print("✓ Saved Figure 4.21: Regime-Specific Performance Analysis (All Sensors)")
#     plt.close()

def figure_4_21_regime_performance():
    """
    Figure 4.21: Regime-Specific Performance Analysis
    Bar chart comparing baseline LSTM vs hybrid LSTM-Transformer MAE across Clean,
    Moderate, and Polluted regimes. Results are averaged across all sensors
    (AVO_001, AVO_002, AVO_003).
    """
    regime_metrics = pd.read_csv('regime_specific_metrics.csv')

    sensors = ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']
    regimes = ['Clean', 'Moderate', 'Polluted']

    filtered = regime_metrics[
        (regime_metrics['sensor'].isin(sensors)) &
        (regime_metrics['model'].isin(['rf', 'mlr', 'svm', 'sgboost', 'lstm', 'transformer', 'lstm_transformer'])) &
        (regime_metrics['regime_label'].isin(regimes))
    ]

    avg_mae = (
        filtered.groupby(['model', 'regime_label'])['mae']
        .mean()
        .unstack('model')
        .reindex(regimes)
    )

    if 'lstm' not in avg_mae or 'lstm_transformer' not in avg_mae:
        raise ValueError("Both LSTM and Hybrid model results are required in the dataset.")

    improvement = ((avg_mae['lstm'] - avg_mae['lstm_transformer']) / avg_mae['lstm']) * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(regimes))
    width = 0.35

    bars1 = ax.bar(x - width/2, avg_mae['lstm'], width, label='LSTM Baseline', color='#A23B72', alpha=0.85, edgecolor='black')
    bars2 = ax.bar(x + width/2, avg_mae['lstm_transformer'], width, label='Hybrid Model', color='#2E86AB', alpha=0.85, edgecolor='black')

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.05, f'{height:.2f}', ha='center', va='bottom', fontsize=9)

    for i, regime in enumerate(regimes):
        y_pos = max(avg_mae.loc[regime, 'lstm'], avg_mae.loc[regime, 'lstm_transformer']) + 0.4
        ax.text(i, y_pos, f'{improvement[regime]:.1f}% ↓', ha='center', va='bottom', fontsize=10, fontweight='bold', color='green')

    ax.set_xlabel('Pollution Regime')
    ax.set_ylabel('Mean Absolute Error (μg/m³)')
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.legend(loc='upper left', framealpha=0.95, fontsize=10)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig('figure_4_21_regime_performance_all_sensors.png', dpi=300, bbox_inches='tight')
    print("✓ Saved Figure 4.21: Regime-Specific Performance Analysis (All Sensors)")
    plt.close()


from pathlib import Path
import joblib
import numpy as np
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SENSOR_ID: str = "AVO_001_PM2.5"
SAVE_DIR: Path = Path("./saved_models")  # Adjust if your path differs

def print_error_statistics() -> None:
    """
    Prints detailed residual and model performance statistics
    for the given SENSOR_ID.
    """
    artifacts_path: Path = SAVE_DIR / SENSOR_ID / "lstm_transformer_artifacts.pkl"
    if not artifacts_path.exists():
        raise FileNotFoundError(f"Missing artifacts for {SENSOR_ID}: {artifacts_path}")

    artifacts = joblib.load(artifacts_path)
    test_data = artifacts["predictions"]["test"]
    y_true: np.ndarray = np.array(test_data["y_true"], dtype=float)
    y_pred: np.ndarray = np.array(test_data["y_pred"], dtype=float)
    residuals: np.ndarray = y_true - y_pred

    n_samples = len(residuals)
    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))
    skew_res = float(stats.skew(residuals))
    kurt_res = float(stats.kurtosis(residuals))
    min_res = float(np.min(residuals))
    max_res = float(np.max(residuals))

    shapiro_stat, shapiro_p = stats.shapiro(residuals[:5000])  # limit for speed/safety
    ks_stat, ks_p = stats.kstest(
        (residuals - mean_res) / std_res, "norm"
    )

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    print("=" * 80)
    print(f"Sensor: {SENSOR_ID}")
    print(f"Number of test samples: {n_samples:,}")
    print("-" * 80)
    print("Residual Statistics:")
    print(f"  Mean (μ): {mean_res:.3f}")
    print(f"  Std Dev (σ): {std_res:.3f}")
    print(f"  Skewness: {skew_res:.3f}")
    print(f"  Kurtosis: {kurt_res:.3f}")
    print(f"  Min: {min_res:.3f}")
    print(f"  Max: {max_res:.3f}")
    print("-" * 80)
    print("Normality Tests:")
    print(f"  Shapiro–Wilk: W={shapiro_stat:.4f}, p={shapiro_p:.4e}")
    print(f"  Kolmogorov–Smirnov: D={ks_stat:.4f}, p={ks_p:.4e}")
    print("-" * 80)
    print("Model Performance Metrics:")
    print(f"  RMSE: {rmse:.3f} µg/m³")
    print(f"  MAE:  {mae:.3f} µg/m³")
    print(f"  R²:   {r2:.3f}")
    print("=" * 80)

   


def main():
    print("="*80)
    print("GENERATING HYBRID MODEL ANALYSIS FIGURES")
    print("="*80)

    # print("\n1. Figure 4.19: Training Convergence Analysis")
    # figure_4_19_learning_curves()

    print("\n2. Figure 4.20: Error Distribution Characteristics")
    # figure_4_20_error_analysis()

    print("\n3. Figure 4.21: Performance Across Concentration Regimes")
    figure_4_21_regime_performance()
    # print_error_statistics()

    print("\n" + "="*80)
    print("✓ All figures generated successfully")
    print("="*80)
    # print("\nGenerated files:")
    # print("  - figure_4_19_hybrid_learning_curves.png")
    # print("  - figure_4_20_hybrid_error_analysis.png")
    # print("  - figure_4_21_regime_performance.png")

if __name__ == "__main__":
    main()
