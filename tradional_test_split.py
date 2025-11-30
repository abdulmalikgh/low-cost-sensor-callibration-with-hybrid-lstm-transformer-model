import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set Times New Roman font globally
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

# Your actual test results from the model runs
results = {
    'AVO_001_PM2.5': {
        'MLR': {'r2': 0.9164, 'rmse': 3.1221, 'mae': 2.2897},
        'RF': {'r2': 0.9252, 'rmse': 2.9536, 'mae': 2.0472},
        'SVM': {'r2': 0.9221, 'rmse': 3.0147, 'mae': 2.2044},
        'XGBoost': {'r2': 0.9338, 'rmse': 2.7786, 'mae': 1.9620}
    },
    'AVO_002_PM2.5': {
        'MLR': {'r2': 0.8904, 'rmse': 3.7998, 'mae': 2.7615},
        'RF': {'r2': 0.9195, 'rmse': 3.2571, 'mae': 2.2760},
        'SVM': {'r2': 0.8882, 'rmse': 3.8379, 'mae': 2.9540},
        'XGBoost': {'r2': 0.9272, 'rmse': 3.0961, 'mae': 2.1685}
    },
    'AVO_003_PM2.5': {
        'MLR': {'r2': 0.9098, 'rmse': 3.2447, 'mae': 2.3823},
        'RF': {'r2': 0.9134, 'rmse': 3.1788, 'mae': 2.2398},
        'SVM': {'r2': 0.9114, 'rmse': 3.2155, 'mae': 2.3151},
        'XGBoost': {'r2': 0.9170, 'rmse': 3.1125, 'mae': 2.2254}
    }
}

# Training results for overfitting analysis
train_results = {
    'AVO_001_PM2.5': {
        'MLR': {'r2': 0.9791}, 'RF': {'r2': 0.9941}, 
        'SVM': {'r2': 0.8341}, 'XGBoost': {'r2': 0.9911}
    },
    'AVO_002_PM2.5': {
        'MLR': {'r2': 0.9810}, 'RF': {'r2': 0.9964},
        'SVM': {'r2': 0.8404}, 'XGBoost': {'r2': 0.9947}
    },
    'AVO_003_PM2.5': {
        'MLR': {'r2': 0.9747}, 'RF': {'r2': 0.9925},
        'SVM': {'r2': 0.8309}, 'XGBoost': {'r2': 0.9891}
    }
}

# Uncalibrated baseline for comparison (from Section 4.2.5)
uncalibrated_rmse = {
    'AVO_001_PM2.5': 18.08,
    'AVO_002_PM2.5': 14.79,
    'AVO_003_PM2.5': 18.50
}

# ====================
# Table 4.6: Test Performance
# ====================
def create_table_46():
    """Generate Table 4.6 with test set performance"""
    
    print("\n" + "="*80)
    print("TABLE 4.6: Traditional Machine Learning Calibration Performance (Test Set)")
    print("="*80)
    
    # Create DataFrame
    data = []
    for model in ['MLR', 'RF', 'SVM', 'XGBoost']:
        row = {'Model': model}
        for sensor in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']:
            r2 = results[sensor][model]['r2']
            rmse = results[sensor][model]['rmse']
            mae = results[sensor][model]['mae']
            row[f'{sensor}_R²'] = f"{r2:.4f}"
            row[f'{sensor}_RMSE'] = f"{rmse:.2f}"
            row[f'{sensor}_MAE'] = f"{mae:.2f}"
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Print in organized format
    print("\n" + "-"*80)
    print(f"{'Model':<12} | {'AVO_001_PM2.5':<30} | {'AVO_002_PM2.5':<30} | {'AVO_003_PM2.5':<30}")
    print(f"{'':12} | {'R²':>8} {'RMSE':>8} {'MAE':>8} | {'R²':>8} {'RMSE':>8} {'MAE':>8} | {'R²':>8} {'RMSE':>8} {'MAE':>8}")
    print("-"*80)
    
    for model in ['MLR', 'RF', 'SVM', 'XGBoost']:
        metrics = []
        for sensor in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']:
            r2 = results[sensor][model]['r2']
            rmse = results[sensor][model]['rmse']
            mae = results[sensor][model]['mae']
            metrics.append(f"{r2:>8.4f} {rmse:>8.2f} {mae:>8.2f}")
        
        print(f"{model:<12} | {metrics[0]} | {metrics[1]} | {metrics[2]}")
    
    print("-"*80)
    print("\nNote: All metrics computed on held-out test set (20% temporal split).")
    print("      RMSE and MAE in µg/m³. Best values per sensor shown in bold in thesis.")
    print("="*80)
    
    # Save to CSV
    df.to_csv('table_4_6_ml_performance.csv', index=False)
    print("\n✓ Saved to table_4_6_ml_performance.csv")
    
    return df

# ====================
# Statistics for Write-up
# ====================
def print_writeup_statistics():
    """Print key statistics for discussion"""
    
    print("\n" + "="*80)
    print("STATISTICS FOR SECTION 4.3.2 WRITE-UP")
    print("="*80)
    
    print("\n📊 MODEL RANKINGS (by test R²):")
    print("-"*40)
    for sensor in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']:
        print(f"\n{sensor}:")
        ranked = sorted(results[sensor].items(), key=lambda x: x[1]['r2'], reverse=True)
        for i, (model, metrics) in enumerate(ranked, 1):
            print(f"  {i}. {model:<10} R²={metrics['r2']:.4f}, RMSE={metrics['rmse']:.2f}")
    
    print("\n📈 IMPROVEMENT OVER UNCALIBRATED BASELINE:")
    print("-"*40)
    for sensor in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']:
        best_model = max(results[sensor].items(), key=lambda x: x[1]['r2'])
        uncalib_rmse = uncalibrated_rmse[sensor]
        calib_rmse = best_model[1]['rmse']
        improvement = ((uncalib_rmse - calib_rmse) / uncalib_rmse) * 100
        print(f"{sensor}:")
        print(f"  Best model: {best_model[0]}")
        print(f"  Uncalibrated RMSE: {uncalib_rmse:.2f} µg/m³")
        print(f"  Calibrated RMSE: {calib_rmse:.2f} µg/m³")
        print(f"  Improvement: {improvement:.1f}%")
    
    print("\n⚠️ OVERFITTING ANALYSIS:")
    print("-"*40)
    for sensor in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']:
        print(f"\n{sensor}:")
        for model in ['MLR', 'RF', 'SVM', 'XGBoost']:
            train_r2 = train_results[sensor][model]['r2']
            test_r2 = results[sensor][model]['r2']
            gap = train_r2 - test_r2
            status = "⚠️ HIGH" if gap > 0.05 else "✓ LOW"
            print(f"  {model:<10} Train={train_r2:.4f}, Test={test_r2:.4f}, Gap={gap:.4f} {status}")
    
    print("\n🎯 CROSS-SENSOR CONSISTENCY:")
    print("-"*40)
    for model in ['MLR', 'RF', 'SVM', 'XGBoost']:
        r2_values = [results[s][model]['r2'] for s in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']]
        rmse_values = [results[s][model]['rmse'] for s in ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']]
        print(f"\n{model}:")
        print(f"  R² range: {min(r2_values):.4f} - {max(r2_values):.4f} (std: {np.std(r2_values):.4f})")
        print(f"  RMSE range: {min(rmse_values):.2f} - {max(rmse_values):.2f} µg/m³")
    
    print("\n💡 KEY FINDINGS:")
    print("-"*40)
    
    # Best overall model
    all_r2 = []
    for sensor in results:
        for model in results[sensor]:
            all_r2.append((sensor, model, results[sensor][model]['r2']))
    best = max(all_r2, key=lambda x: x[2])
    print(f"1. Best overall: {best[1]} on {best[0]} (R²={best[2]:.4f})")
    
    # Average performance
    avg_r2_by_model = {}
    for model in ['MLR', 'RF', 'SVM', 'XGBoost']:
        avg_r2_by_model[model] = np.mean([results[s][model]['r2'] for s in results])
    best_avg_model = max(avg_r2_by_model.items(), key=lambda x: x[1])
    print(f"2. Best average performance: {best_avg_model[0]} (mean R²={best_avg_model[1]:.4f})")
    
    # Sensor comparison
    avg_r2_by_sensor = {}
    for sensor in results:
        avg_r2_by_sensor[sensor] = np.mean([results[sensor][m]['r2'] for m in results[sensor]])
    best_sensor = max(avg_r2_by_sensor.items(), key=lambda x: x[1])
    print(f"3. Best sensor: {best_sensor[0]} (mean R²={best_sensor[1]:.4f})")
    
    # Improvement magnitude
    avg_improvement = np.mean([
        ((uncalibrated_rmse[s] - min([results[s][m]['rmse'] for m in results[s]])) / uncalibrated_rmse[s]) * 100
        for s in results
    ])
    print(f"4. Average RMSE improvement: {avg_improvement:.1f}%")
    
    print("\n" + "="*80)

# ====================
# Figure 4.8: Scatter Plots
# ====================
def create_figure_48(predictions_dict=None):
    """
    Create Figure 4.8: Predicted vs Actual scatter plots for best model
    
    Note: This requires actual predictions. If you have saved predictions,
    pass them as predictions_dict = {sensor: {'y_true': array, 'y_pred': array}}
    Otherwise, this creates a template showing what the figure should look like.
    """
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    sensors = ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']
    panel_labels = ['(a)', '(b)', '(c)']
    
    for idx, (sensor, ax) in enumerate(zip(sensors, axes)):
        # Find best model for this sensor
        best_model = max(results[sensor].items(), key=lambda x: x[1]['r2'])
        model_name = best_model[0]
        r2 = best_model[1]['r2']
        rmse = best_model[1]['rmse']
        mae = best_model[1]['mae']
        
        if predictions_dict and sensor in predictions_dict:
            # Use actual predictions if provided
            y_true = predictions_dict[sensor]['y_true']
            y_pred = predictions_dict[sensor]['y_pred']
        else:
            # Create synthetic data for template (you'll replace with actual)
            print(f"⚠️ No predictions for {sensor}, creating template...")
            np.random.seed(42 + idx)
            y_true = np.random.lognormal(3, 0.8, 1000)
            noise = np.random.normal(0, rmse, 1000)
            y_pred = y_true * np.sqrt(r2) + noise
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=20, edgecolors='k', linewidths=0.3)
        
        # 1:1 line
        max_val = max(y_true.max(), y_pred.max())
        min_val = min(y_true.min(), y_pred.min())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')
        
        # Labels and formatting
        ax.set_xlabel('Reference PM₂.₅ (µg/m³)', fontsize=11)
        ax.set_ylabel(f'{sensor} Predicted (µg/m³)', fontsize=11)
        ax.set_title(f'{sensor}\n{model_name} Model', fontsize=12, fontweight='bold')
        
        # Statistics box
        textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.2f} µg/m³\nMAE = {mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        # Panel label
        ax.text(0.02, 0.98, panel_labels[idx], transform=ax.transAxes, 
                fontsize=14, fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')
    
    fig.suptitle('Figure 4.8: Traditional ML Calibration Performance - Best Model per Sensor', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig('fig_4_8_ml_scatter_plots.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved to fig_4_8_ml_scatter_plots.png")
    plt.show()

# ====================
# Main Execution
# ====================
if __name__ == "__main__":
    print("\nGenerating Section 4.3.2 Analysis...")
    
    # Create table
    table_df = create_table_46()
    
    # Print statistics
    print_writeup_statistics()
    
    # Create figure (template - you need actual predictions for real version)
    print("\n" + "="*80)
    print("CREATING FIGURE 4.8")
    print("="*80)
    print("\nNote: To create Figure 4.8 with actual predictions, you need to:")
    print("1. Load your saved models")
    print("2. Make predictions on test set")
    print("3. Pass predictions to create_figure_48()")
    print("\nCreating template version for now...")
    create_figure_48()
    
    print("\n✅ Section 4.3.2 analysis complete!")
    print("\nGenerated files:")
    print("  📋 table_4_6_ml_performance.csv")
    print("  📊 fig_4_8_ml_scatter_plots.png")