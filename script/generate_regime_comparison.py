import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style for professional charts
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12

def load_results(results_path):
    """Load the saved results from pickle file"""
    with open(results_path, 'rb') as f:
        data = pickle.load(f)
    return data['all_results']


def generate_regime_vs_non_regime_comparison(regime_results, non_regime_results):
    """
    Generate grouped bar charts comparing regime-based vs non-regime results
    For each sensor: shows all models with regime vs non-regime side by side
    """
    print("\n📊 Generating Regime vs Non-Regime Comparison Charts...")
    print("="*80)

    sensors = list(regime_results.keys())
    sensor_labels = [s.replace('_PM2.5', '') for s in sensors]
    model_types = list(regime_results[sensors[0]].keys())
    model_labels = [m.upper() for m in model_types]

    print(f"Sensors: {sensor_labels}")
    print(f"Models: {model_labels}")

    # Create figure with 3 rows (one for each metric) and 3 columns (one for each sensor)
    fig, axes = plt.subplots(3, 3, figsize=(48, 24))

    # Process each sensor
    for col_idx, (sensor, sensor_label) in enumerate(zip(sensors, sensor_labels)):
        print(f"\n   Processing {sensor_label}...")

        # Extract metrics for all models - REGIME
        regime_r2 = []
        regime_rmse = []
        regime_mae = []

        # Extract metrics for all models - NON-REGIME
        non_regime_r2 = []
        non_regime_rmse = []
        non_regime_mae = []

        for model_type in model_types:
            # Regime metrics
            regime_metrics = regime_results[sensor][model_type]['test']
            regime_r2.append(regime_metrics[0])
            regime_rmse.append(regime_metrics[1])
            regime_mae.append(regime_metrics[2])

            # Non-regime metrics
            non_regime_metrics = non_regime_results[sensor][model_type]['test']
            non_regime_r2.append(non_regime_metrics[0])
            non_regime_rmse.append(non_regime_metrics[1])
            non_regime_mae.append(non_regime_metrics[2])

        # Set up bar positions
        x = np.arange(len(model_types))
        width = 0.35

        # ============ Plot R² scores ============
        ax_r2 = axes[0, col_idx]
        bars1 = ax_r2.bar(x - width/2, regime_r2, width, label='Regime-Based',
                          color='#2E86AB', edgecolor='black', linewidth=2)
        bars2 = ax_r2.bar(x + width/2, non_regime_r2, width, label='Non-Regime',
                          color='#A23B72', edgecolor='black', linewidth=2)

        ax_r2.set_ylabel('R² Score', fontweight='bold', fontsize=24)
        ax_r2.set_title(f'{sensor_label} - R² Comparison', fontweight='bold', fontsize=26)
        ax_r2.set_xticks(x)
        ax_r2.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=18, fontweight='bold')
        ax_r2.grid(axis='y', alpha=0.3, linewidth=1.5)
        ax_r2.set_ylim([0, 1.08])
        ax_r2.tick_params(axis='y', labelsize=20, width=2.5)
        for label in ax_r2.get_yticklabels():
            label.set_fontweight('bold')

        # Add value labels on bars
        for bar, val in zip(bars1, regime_r2):
            height = bar.get_height()
            ax_r2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                      f'{val:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold')
        for bar, val in zip(bars2, non_regime_r2):
            height = bar.get_height()
            ax_r2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                      f'{val:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

        # Add legend only on first subplot
        if col_idx == 0:
            ax_r2.legend(loc='upper left', fontsize=20, frameon=True, edgecolor='black')

        # ============ Plot RMSE scores ============
        ax_rmse = axes[1, col_idx]
        bars1 = ax_rmse.bar(x - width/2, regime_rmse, width, label='Regime-Based',
                           color='#2E86AB', edgecolor='black', linewidth=2)
        bars2 = ax_rmse.bar(x + width/2, non_regime_rmse, width, label='Non-Regime',
                           color='#A23B72', edgecolor='black', linewidth=2)

        ax_rmse.set_ylabel('RMSE (µg/m³)', fontweight='bold', fontsize=24)
        ax_rmse.set_title(f'{sensor_label} - RMSE Comparison', fontweight='bold', fontsize=26)
        ax_rmse.set_xticks(x)
        ax_rmse.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=18, fontweight='bold')
        ax_rmse.grid(axis='y', alpha=0.3, linewidth=1.5)
        max_rmse = max(max(regime_rmse), max(non_regime_rmse))
        ax_rmse.set_ylim([0, max_rmse * 1.15])
        ax_rmse.tick_params(axis='y', labelsize=20, width=2.5)
        for label in ax_rmse.get_yticklabels():
            label.set_fontweight('bold')

        # Add value labels on bars
        for bar, val in zip(bars1, regime_rmse):
            height = bar.get_height()
            ax_rmse.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=16, fontweight='bold')
        for bar, val in zip(bars2, non_regime_rmse):
            height = bar.get_height()
            ax_rmse.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

        # ============ Plot MAE scores ============
        ax_mae = axes[2, col_idx]
        bars1 = ax_mae.bar(x - width/2, regime_mae, width, label='Regime-Based',
                          color='#2E86AB', edgecolor='black', linewidth=2)
        bars2 = ax_mae.bar(x + width/2, non_regime_mae, width, label='Non-Regime',
                          color='#A23B72', edgecolor='black', linewidth=2)

        ax_mae.set_ylabel('MAE (µg/m³)', fontweight='bold', fontsize=24)
        ax_mae.set_title(f'{sensor_label} - MAE Comparison', fontweight='bold', fontsize=26)
        ax_mae.set_xticks(x)
        ax_mae.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=18, fontweight='bold')
        ax_mae.grid(axis='y', alpha=0.3, linewidth=1.5)
        max_mae = max(max(regime_mae), max(non_regime_mae))
        ax_mae.set_ylim([0, max_mae * 1.15])
        ax_mae.tick_params(axis='y', labelsize=20, width=2.5)
        for label in ax_mae.get_yticklabels():
            label.set_fontweight('bold')

        # Add value labels on bars
        for bar, val in zip(bars1, regime_mae):
            height = bar.get_height()
            ax_mae.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=16, fontweight='bold')
        for bar, val in zip(bars2, non_regime_mae):
            height = bar.get_height()
            ax_mae.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

    plt.tight_layout()
    output_file = Path('./charts/regime_vs_non_regime_comparison.png')
    output_file.parent.mkdir(exist_ok=True)
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"\n✅ Saved: {output_file}")
    plt.close()

    # Print comparison summary
    print("\n" + "="*100)
    print("REGIME VS NON-REGIME COMPARISON SUMMARY:")
    print("="*100)

    for sensor, sensor_label in zip(sensors, sensor_labels):
        print(f"\n{sensor_label}:")
        print("-"*100)
        print(f"{'Model':<20} {'Regime R²':<12} {'Non-Regime R²':<15} {'Difference':<12} {'Winner':<10}")
        print("-"*100)

        for i, model_type in enumerate(model_types):
            regime_r2_val = regime_results[sensor][model_type]['test'][0]
            non_regime_r2_val = non_regime_results[sensor][model_type]['test'][0]
            diff = regime_r2_val - non_regime_r2_val
            winner = "Regime" if diff > 0 else "Non-Regime"

            print(f"{model_type.upper():<20} {regime_r2_val:<12.4f} {non_regime_r2_val:<15.4f} {diff:+.4f}       {winner}")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("GENERATING REGIME VS NON-REGIME COMPARISON CHARTS")
    print("="*80)

    # You need to specify the paths to your regime and non-regime results
    # The earlier file (022821) appears to be regime-based
    # The later file (030400) appears to be non-regime
    regime_results_path = Path('./saved_results/all_results_20250930_022821.pkl')
    non_regime_results_path = Path('./saved_results/all_results_20250930_030400.pkl')

    print(f"Loading Regime Results: {regime_results_path}")
    regime_results = load_results(regime_results_path)

    print(f"Loading Non-Regime Results: {non_regime_results_path}")
    non_regime_results = load_results(non_regime_results_path)

    # Generate comparison chart
    generate_regime_vs_non_regime_comparison(regime_results, non_regime_results)

    print("\n" + "="*80)
    print("✅ REGIME VS NON-REGIME COMPARISON CHART GENERATED!")
    print("="*80)
    print("📁 Check: ./charts/regime_vs_non_regime_comparison.png")
    print("="*80)