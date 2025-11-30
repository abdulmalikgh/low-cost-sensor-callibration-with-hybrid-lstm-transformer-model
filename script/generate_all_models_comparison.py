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


def generate_all_models_comparison(all_results):
    """
    Generate bar charts comparing ALL models for each sensor
    Separate charts for R², RMSE, and MAE
    """
    print("\n📊 Generating All Models Comparison Charts...")
    print("="*80)

    sensors = list(all_results.keys())
    sensor_labels = [s.replace('_PM2.5', '') for s in sensors]

    # Get all model types
    model_types = list(all_results[sensors[0]].keys())
    model_labels = [m.upper() for m in model_types]

    print(f"Sensors: {sensor_labels}")
    print(f"Models: {model_labels}")

    # Create figure with 3 rows (one for each metric) and 3 columns (one for each sensor)
    # Increased size for better visibility in PowerPoint
    fig, axes = plt.subplots(3, 3, figsize=(48, 24))

    # Color palette for models
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_types)))

    # Create legend patches for models
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=colors[i], edgecolor='black', label=model_labels[i])
                     for i in range(len(model_types))]

    # Process each sensor
    for col_idx, (sensor, sensor_label) in enumerate(zip(sensors, sensor_labels)):
        print(f"\n   Processing {sensor_label}...")

        # Extract metrics for all models
        r2_scores = []
        rmse_scores = []
        mae_scores = []

        for model_type in model_types:
            metrics = all_results[sensor][model_type]['test']  # (R2, RMSE, MAE)
            r2_scores.append(metrics[0])
            rmse_scores.append(metrics[1])
            mae_scores.append(metrics[2])

        # Plot R² scores
        ax_r2 = axes[0, col_idx]
        bars = ax_r2.bar(range(len(model_types)), r2_scores, color=colors, edgecolor='black', linewidth=2)
        ax_r2.set_ylabel('R² Score', fontweight='bold', fontsize=24)
        ax_r2.set_title(f'{sensor_label} - R² Scores', fontweight='bold', fontsize=26)
        ax_r2.set_xticks([])  # Remove x-axis labels
        ax_r2.grid(axis='y', alpha=0.3, linewidth=1.5)
        # Add padding at the top for labels
        ax_r2.set_ylim([0, 1.08])
        # Make y-axis tick labels more visible
        ax_r2.tick_params(axis='y', labelsize=20, width=2.5)
        for label in ax_r2.get_yticklabels():
            label.set_fontweight('bold')

        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, r2_scores)):
            height = bar.get_height()
            ax_r2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                      f'{val:.3f}', ha='center', va='bottom', fontsize=28, fontweight='bold')

        # Highlight best model
        best_idx = np.argmax(r2_scores)
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)

        # Plot RMSE scores
        ax_rmse = axes[1, col_idx]
        bars = ax_rmse.bar(range(len(model_types)), rmse_scores, color=colors, edgecolor='black', linewidth=2)
        ax_rmse.set_ylabel('RMSE (µg/m³)', fontweight='bold', fontsize=24)
        ax_rmse.set_title(f'{sensor_label} - RMSE', fontweight='bold', fontsize=26)
        ax_rmse.set_xticks([])  # Remove x-axis labels
        ax_rmse.grid(axis='y', alpha=0.3, linewidth=1.5)
        # Add padding at the top for labels
        max_rmse = max(rmse_scores)
        ax_rmse.set_ylim([0, max_rmse * 1.15])
        # Make y-axis tick labels more visible
        ax_rmse.tick_params(axis='y', labelsize=20, width=2.5)
        for label in ax_rmse.get_yticklabels():
            label.set_fontweight('bold')

        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, rmse_scores)):
            height = bar.get_height()
            ax_rmse.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=28, fontweight='bold')

        # Highlight best model (lowest RMSE)
        best_idx = np.argmin(rmse_scores)
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)

        # Plot MAE scores
        ax_mae = axes[2, col_idx]
        bars = ax_mae.bar(range(len(model_types)), mae_scores, color=colors, edgecolor='black', linewidth=2)
        ax_mae.set_ylabel('MAE (µg/m³)', fontweight='bold', fontsize=24)
        ax_mae.set_title(f'{sensor_label} - MAE', fontweight='bold', fontsize=26)
        ax_mae.set_xticks([])  # Remove x-axis labels
        ax_mae.grid(axis='y', alpha=0.3, linewidth=1.5)
        # Add padding at the top for labels
        max_mae = max(mae_scores)
        ax_mae.set_ylim([0, max_mae * 1.15])
        # Make y-axis tick labels more visible
        ax_mae.tick_params(axis='y', labelsize=20, width=2.5)
        for label in ax_mae.get_yticklabels():
            label.set_fontweight('bold')

        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, mae_scores)):
            height = bar.get_height()
            ax_mae.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=28, fontweight='bold')

        # Highlight best model (lowest MAE)
        best_idx = np.argmin(mae_scores)
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)

    # Add legend at the bottom center with larger font
    fig.legend(handles=legend_patches, loc='lower center', ncol=len(model_types),
              bbox_to_anchor=(0.5, -0.01), fontsize=22, frameon=True,
              edgecolor='black', fancybox=True, shadow=True)

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    output_file = Path('./charts/all_models_comparison.png')
    output_file.parent.mkdir(exist_ok=True)
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"\n✅ Saved: {output_file}")
    plt.close()

    # Print summary table
    print("\n" + "="*100)
    print("DETAILED PERFORMANCE SUMMARY:")
    print("="*100)
    print(f"{'Sensor':<15} {'Model':<20} {'R²':<10} {'RMSE':<10} {'MAE':<10}")
    print("-"*100)

    for sensor, sensor_label in zip(sensors, sensor_labels):
        print(f"\n{sensor_label}:")
        print("-"*100)

        # Sort by R² (descending)
        model_metrics = []
        for model_type in model_types:
            metrics = all_results[sensor][model_type]['test']
            model_metrics.append((model_type.upper(), metrics[0], metrics[1], metrics[2]))

        model_metrics.sort(key=lambda x: x[1], reverse=True)

        for model, r2, rmse, mae in model_metrics:
            marker = "🏆" if model == model_metrics[0][0] else "  "
            print(f"{marker} {'':<13} {model:<20} {r2:<10.4f} {rmse:<10.2f} {mae:<10.2f}")


def generate_model_ranking_chart(all_results):
    """
    Generate a ranking chart showing best to worst models for each metric
    """
    print("\n📊 Generating Model Ranking Chart...")
    print("="*80)

    sensors = list(all_results.keys())
    sensor_labels = [s.replace('_PM2.5', '') for s in sensors]
    model_types = list(all_results[sensors[0]].keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    metrics_names = ['R²', 'RMSE', 'MAE']
    metric_indices = [0, 1, 2]

    for metric_idx, (metric_name, ax) in enumerate(zip(metrics_names, axes)):
        # Collect average performance across sensors
        avg_scores = []
        for model_type in model_types:
            scores = []
            for sensor in sensors:
                metrics = all_results[sensor][model_type]['test']
                scores.append(metrics[metric_indices[metric_idx]])
            avg_scores.append(np.mean(scores))

        # Sort models by performance
        if metric_idx == 0:  # R² - higher is better
            sorted_indices = np.argsort(avg_scores)[::-1]
        else:  # RMSE, MAE - lower is better
            sorted_indices = np.argsort(avg_scores)

        sorted_models = [model_types[i].upper() for i in sorted_indices]
        sorted_scores = [avg_scores[i] for i in sorted_indices]

        # Create horizontal bar chart
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_models)))
        if metric_idx > 0:  # Reverse colors for RMSE and MAE (lower is better)
            colors = colors[::-1]

        bars = ax.barh(range(len(sorted_models)), sorted_scores, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_yticks(range(len(sorted_models)))
        ax.set_yticklabels(sorted_models, fontweight='bold')
        ax.set_xlabel(f'{metric_name} (Average across sensors)', fontweight='bold')
        ax.set_title(f'Model Ranking by {metric_name}', fontweight='bold', fontsize=13)
        ax.grid(axis='x', alpha=0.3)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, sorted_scores)):
            width = bar.get_width()
            ax.text(width + (0.01 if metric_idx == 0 else 0.1), bar.get_y() + bar.get_height()/2.,
                   f'{val:.3f}' if metric_idx == 0 else f'{val:.2f}',
                   ha='left', va='center', fontweight='bold', fontsize=9)

        # Highlight best model
        bars[0].set_edgecolor('red')
        bars[0].set_linewidth(3)

    plt.tight_layout()
    output_file = Path('./charts/model_ranking.png')
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"✅ Saved: {output_file}")
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*80)
    print("GENERATING ALL MODELS COMPARISON CHARTS")
    print("="*80)
    print("Using saved results from model.py - NO MODEL LOADING REQUIRED!")
    print("="*80)

    # Load results from model.py
    all_results = load_results_from_model()

    # Generate comparison charts
    generate_all_models_comparison(all_results)
    generate_model_ranking_chart(all_results)

    print("\n" + "="*80)
    print("✅ ALL CHARTS GENERATED SUCCESSFULLY!")
    print("="*80)
    print("📁 Check the './charts' directory for:")
    print("   - all_models_comparison.png (3x3 grid of all models for each sensor)")
    print("   - model_ranking.png (Overall ranking across sensors)")
    print("="*80)