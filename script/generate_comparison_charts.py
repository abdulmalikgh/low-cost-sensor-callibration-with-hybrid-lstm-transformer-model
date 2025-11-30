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

def load_results_from_model():
    """Load the saved results from model.py"""
    results_path = Path('./saved_results/all_results_20250930_030400.pkl')

    with open(results_path, 'rb') as f:
        data = pickle.load(f)

    return data['all_results']


def generate_comparison_summary_from_metrics(all_results, best_model_type='lstm_transformer'):
    """
    Generate comparison summary using ONLY the metrics from saved results
    No model loading or predictions needed!
    """
    print("\n📊 Generating Comparison Summary from Saved Metrics...")
    print("="*80)

    # Get raw metrics from data
    data_path = Path('./data/afriset_12_months_data.xlsx')
    df = pd.read_excel(data_path)

    TARGET_COL = "FEM_T640_PM2.5"
    df = df.dropna(subset=[TARGET_COL]).copy()
    df["RH"] = df["RH"].clip(upper=100)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    sensors = list(all_results.keys())
    sensor_labels = [s.replace('_PM2.5', '') for s in sensors]

    # Calculate raw metrics for each sensor
    all_raw_r2 = []
    all_raw_rmse = []
    all_raw_mae = []

    for sensor in sensors:
        print(f"   Processing {sensor}...")

        # Handle missing values
        if sensor == 'AVO_002_PM2.5':
            df_sensor = df.dropna(subset=[sensor]).reset_index(drop=True)
        else:
            df_sensor = df.copy()
            df_sensor[sensor] = df_sensor[sensor].interpolate(method="linear").fillna(df_sensor[sensor].median())

        features = [sensor, 'RH', 'Temp']
        X = df_sensor[features].values
        y = df_sensor[TARGET_COL].values

        # Split (same as training)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Raw sensor readings
        raw_values = X_test[:, 0]

        # Calculate raw metrics
        raw_r2 = r2_score(y_test, raw_values)
        raw_rmse = np.sqrt(mean_squared_error(y_test, raw_values))
        raw_mae = mean_absolute_error(y_test, raw_values)

        all_raw_r2.append(raw_r2)
        all_raw_rmse.append(raw_rmse)
        all_raw_mae.append(raw_mae)

    # Get calibrated metrics from saved results
    all_cal_r2 = []
    all_cal_rmse = []
    all_cal_mae = []

    for sensor in sensors:
        metrics = all_results[sensor][best_model_type]['test']  # (R2, RMSE, MAE)
        all_cal_r2.append(metrics[0])
        all_cal_rmse.append(metrics[1])
        all_cal_mae.append(metrics[2])

    # Create comparison chart with much larger size for PowerPoint
    fig, axes = plt.subplots(2, 2, figsize=(36, 18))

    # R² comparison with better colors
    ax1 = axes[0, 0]
    x = np.arange(len(sensor_labels))
    width = 0.35
    # Better color scheme
    ax1.bar(x - width/2, all_raw_r2, width, label='Raw', color='#FF6B6B', edgecolor='black', linewidth=2)
    ax1.bar(x + width/2, all_cal_r2, width, label='Calibrated', color='#4ECDC4', edgecolor='black', linewidth=2)
    ax1.set_ylabel('R² Score', fontweight='bold', fontsize=26)
    ax1.set_title('R² Comparison: Raw vs Calibrated', fontweight='bold', fontsize=28)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sensor_labels, fontsize=24, fontweight='bold')
    ax1.legend(fontsize=24, frameon=True, shadow=True, loc='lower left')
    ax1.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax1.set_ylim([min(all_raw_r2) - 0.1, 1.1])
    ax1.tick_params(axis='y', labelsize=22, width=2.5)
    for label in ax1.get_yticklabels():
        label.set_fontweight('bold')

    for i, v in enumerate(all_raw_r2):
        ax1.text(i - width/2, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
    for i, v in enumerate(all_cal_r2):
        ax1.text(i + width/2, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')

    # RMSE comparison with better colors
    ax2 = axes[0, 1]
    ax2.bar(x - width/2, all_raw_rmse, width, label='Raw', color='#FF6B6B', edgecolor='black', linewidth=2)
    ax2.bar(x + width/2, all_cal_rmse, width, label='Calibrated', color='#4ECDC4', edgecolor='black', linewidth=2)
    ax2.set_ylabel('RMSE (µg/m³)', fontweight='bold', fontsize=26)
    ax2.set_title('RMSE Comparison: Raw vs Calibrated', fontweight='bold', fontsize=28)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sensor_labels, fontsize=24, fontweight='bold')
    ax2.legend(fontsize=24, frameon=True, shadow=True, loc='upper left')
    ax2.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax2.set_ylim([0, max(all_raw_rmse) * 1.20])
    ax2.tick_params(axis='y', labelsize=22, width=2.5)
    for label in ax2.get_yticklabels():
        label.set_fontweight('bold')

    for i, v in enumerate(all_raw_rmse):
        ax2.text(i - width/2, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
    for i, v in enumerate(all_cal_rmse):
        ax2.text(i + width/2, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontsize=22, fontweight='bold')

    # MAE comparison with better colors
    ax3 = axes[1, 0]
    ax3.bar(x - width/2, all_raw_mae, width, label='Raw', color='#FF6B6B', edgecolor='black', linewidth=2)
    ax3.bar(x + width/2, all_cal_mae, width, label='Calibrated', color='#4ECDC4', edgecolor='black', linewidth=2)
    ax3.set_ylabel('MAE (µg/m³)', fontweight='bold', fontsize=26)
    ax3.set_title('MAE Comparison: Raw vs Calibrated', fontweight='bold', fontsize=28)
    ax3.set_xticks(x)
    ax3.set_xticklabels(sensor_labels, fontsize=24, fontweight='bold')
    ax3.legend(fontsize=24, frameon=True, shadow=True, loc='upper left')
    ax3.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax3.set_ylim([0, max(all_raw_mae) * 1.20])
    ax3.tick_params(axis='y', labelsize=22, width=2.5)
    for label in ax3.get_yticklabels():
        label.set_fontweight('bold')

    for i, v in enumerate(all_raw_mae):
        ax3.text(i - width/2, v + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
    for i, v in enumerate(all_cal_mae):
        ax3.text(i + width/2, v + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=22, fontweight='bold')

    # Summary table with better styling
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Calculate improvements
    r2_improvements = [(c - r) / (1 - r) * 100 if r < 1 else 0 for r, c in zip(all_raw_r2, all_cal_r2)]
    rmse_improvements = [(r - c) / r * 100 for r, c in zip(all_raw_rmse, all_cal_rmse)]
    mae_improvements = [(r - c) / r * 100 for r, c in zip(all_raw_mae, all_cal_mae)]

    table_data = []
    table_data.append(['Metric', 'Raw (Avg)', 'Calibrated (Avg)', 'Improvement'])
    table_data.append(['R²', f'{np.mean(all_raw_r2):.4f}', f'{np.mean(all_cal_r2):.4f}',
                      f'+{np.mean([c - r for r, c in zip(all_raw_r2, all_cal_r2)]):.4f}'])
    table_data.append(['RMSE', f'{np.mean(all_raw_rmse):.2f}', f'{np.mean(all_cal_rmse):.2f}',
                      f'-{np.mean(rmse_improvements):.1f}%'])
    table_data.append(['MAE', f'{np.mean(all_raw_mae):.2f}', f'{np.mean(all_cal_mae):.2f}',
                      f'-{np.mean(mae_improvements):.1f}%'])

    # Position table lower in the subplot with better spacing
    table = ax4.table(cellText=table_data, cellLoc='center',
                     bbox=[0.05, 0.2, 0.9, 0.6],  # [left, bottom, width, height]
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(24)
    table.scale(1.2, 1.5)

    # Style header row with better color
    for i in range(4):
        table[(0, i)].set_facecolor('#2C3E50')
        table[(0, i)].set_text_props(weight='bold', color='white', fontsize=26)

    # Alternate row colors with better scheme
    colors = ['#ECF0F1', '#BDC3C7']
    for i in range(1, 4):
        for j in range(4):
            table[(i, j)].set_facecolor(colors[i % 2])
            table[(i, j)].set_text_props(fontsize=24, weight='bold')
            table[(i, j)].set_edgecolor('black')
            table[(i, j)].set_linewidth(2)

    # Position title above table
    ax4.text(0.5, 0.95, f'Overall Calibration Performance Summary\n({best_model_type.upper()} Model)',
            ha='center', va='top', fontweight='bold', fontsize=28,
            transform=ax4.transAxes)

    plt.tight_layout()
    output_file = Path('./charts/calibration_comparison_summary.png')
    output_file.parent.mkdir(exist_ok=True)
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"\n✅ Saved: {output_file}")

    # Save individual charts
    print("\n📊 Saving individual charts...")

    # Save R² chart
    fig_r2, ax_r2 = plt.subplots(figsize=(16, 8))
    ax_r2.bar(x - width/2, all_raw_r2, width, label='Raw', color='#FF6B6B', edgecolor='black', linewidth=2)
    ax_r2.bar(x + width/2, all_cal_r2, width, label='Calibrated', color='#4ECDC4', edgecolor='black', linewidth=2)
    ax_r2.set_ylabel('R² Score', fontweight='bold', fontsize=18)
    ax_r2.set_title('R² Comparison: Raw vs Calibrated', fontweight='bold', fontsize=20)
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(sensor_labels, fontsize=16, fontweight='bold')
    ax_r2.legend(fontsize=16, frameon=True, shadow=True, loc='lower left')
    ax_r2.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax_r2.set_ylim([min(all_raw_r2) - 0.1, 1.1])
    ax_r2.tick_params(axis='y', labelsize=14, width=2.5)
    for label in ax_r2.get_yticklabels():
        label.set_fontweight('bold')
    for i, v in enumerate(all_raw_r2):
        ax_r2.text(i - width/2, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    for i, v in enumerate(all_cal_r2):
        ax_r2.text(i + width/2, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    plt.tight_layout()
    r2_file = Path('./charts/r2_comparison.png')
    plt.savefig(r2_file, bbox_inches='tight', dpi=300)
    print(f"   ✅ Saved: {r2_file}")
    plt.close()

    # Save RMSE chart
    fig_rmse, ax_rmse = plt.subplots(figsize=(16, 8))
    ax_rmse.bar(x - width/2, all_raw_rmse, width, label='Raw', color='#FF6B6B', edgecolor='black', linewidth=2)
    ax_rmse.bar(x + width/2, all_cal_rmse, width, label='Calibrated', color='#4ECDC4', edgecolor='black', linewidth=2)
    ax_rmse.set_ylabel('RMSE (µg/m³)', fontweight='bold', fontsize=18)
    ax_rmse.set_title('RMSE Comparison: Raw vs Calibrated', fontweight='bold', fontsize=20)
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(sensor_labels, fontsize=16, fontweight='bold')
    ax_rmse.legend(fontsize=16, frameon=True, shadow=True, loc='upper left')
    ax_rmse.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax_rmse.set_ylim([0, max(all_raw_rmse) * 1.20])
    ax_rmse.tick_params(axis='y', labelsize=14, width=2.5)
    for label in ax_rmse.get_yticklabels():
        label.set_fontweight('bold')
    for i, v in enumerate(all_raw_rmse):
        ax_rmse.text(i - width/2, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    for i, v in enumerate(all_cal_rmse):
        ax_rmse.text(i + width/2, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    plt.tight_layout()
    rmse_file = Path('./charts/rmse_comparison.png')
    plt.savefig(rmse_file, bbox_inches='tight', dpi=300)
    print(f"   ✅ Saved: {rmse_file}")
    plt.close()

    # Save MAE chart
    fig_mae, ax_mae = plt.subplots(figsize=(16, 8))
    ax_mae.bar(x - width/2, all_raw_mae, width, label='Raw', color='#FF6B6B', edgecolor='black', linewidth=2)
    ax_mae.bar(x + width/2, all_cal_mae, width, label='Calibrated', color='#4ECDC4', edgecolor='black', linewidth=2)
    ax_mae.set_ylabel('MAE (µg/m³)', fontweight='bold', fontsize=18)
    ax_mae.set_title('MAE Comparison: Raw vs Calibrated', fontweight='bold', fontsize=20)
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(sensor_labels, fontsize=16, fontweight='bold')
    ax_mae.legend(fontsize=16, frameon=True, shadow=True, loc='upper left')
    ax_mae.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax_mae.set_ylim([0, max(all_raw_mae) * 1.20])
    ax_mae.tick_params(axis='y', labelsize=14, width=2.5)
    for label in ax_mae.get_yticklabels():
        label.set_fontweight('bold')
    for i, v in enumerate(all_raw_mae):
        ax_mae.text(i - width/2, v + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    for i, v in enumerate(all_cal_mae):
        ax_mae.text(i + width/2, v + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    plt.tight_layout()
    mae_file = Path('./charts/mae_comparison.png')
    plt.savefig(mae_file, bbox_inches='tight', dpi=300)
    print(f"   ✅ Saved: {mae_file}")
    plt.close()

    # Save summary table only
    fig_table, ax_table = plt.subplots(figsize=(16, 8))
    ax_table.axis('off')

    table_summary = ax_table.table(cellText=table_data, cellLoc='center',
                     bbox=[0.1, 0.3, 0.8, 0.4],
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table_summary.auto_set_font_size(False)
    table_summary.set_fontsize(18)
    table_summary.scale(1.2, 2)

    for i in range(4):
        table_summary[(0, i)].set_facecolor('#2C3E50')
        table_summary[(0, i)].set_text_props(weight='bold', color='white', fontsize=20)

    for i in range(1, 4):
        for j in range(4):
            table_summary[(i, j)].set_facecolor(colors[i % 2])
            table_summary[(i, j)].set_text_props(fontsize=18, weight='bold')
            table_summary[(i, j)].set_edgecolor('black')
            table_summary[(i, j)].set_linewidth(2)

    ax_table.text(0.5, 0.75, f'Overall Calibration Performance Summary\n({best_model_type.upper()} Model)',
            ha='center', va='top', fontweight='bold', fontsize=22,
            transform=ax_table.transAxes)

    plt.tight_layout()
    table_file = Path('./charts/summary_table.png')
    plt.savefig(table_file, bbox_inches='tight', dpi=300)
    print(f"   ✅ Saved: {table_file}")
    plt.close()

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY OF RESULTS:")
    print("="*80)
    for i, (sensor, label) in enumerate(zip(sensors, sensor_labels)):
        print(f"\n{label}:")
        print(f"  Raw:        R²={all_raw_r2[i]:.4f}, RMSE={all_raw_rmse[i]:.2f}, MAE={all_raw_mae[i]:.2f}")
        print(f"  Calibrated: R²={all_cal_r2[i]:.4f}, RMSE={all_cal_rmse[i]:.2f}, MAE={all_cal_mae[i]:.2f}")
        print(f"  Improvement: ΔR²={all_cal_r2[i]-all_raw_r2[i]:+.4f}, RMSE↓{rmse_improvements[i]:.1f}%, MAE↓{mae_improvements[i]:.1f}%")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("GENERATING COMPARISON SUMMARY FROM SAVED METRICS")
    print("="*80)
    print("Using saved results from model.py - NO MODEL LOADING REQUIRED!")
    print("="*80)

    # Load results from model.py
    all_results = load_results_from_model()

    # Generate comparison chart
    generate_comparison_summary_from_metrics(all_results, best_model_type='lstm_transformer')

    print("\n" + "="*80)
    print("✅ CHART GENERATION COMPLETE!")
    print("="*80)
    print("📁 Check the './charts' directory for:")
    print("   - calibration_comparison_summary.png (combined view)")
    print("   - r2_comparison.png (individual R² chart)")
    print("   - rmse_comparison.png (individual RMSE chart)")
    print("   - mae_comparison.png (individual MAE chart)")
    print("   - summary_table.png (summary table only)")
    print("="*80)