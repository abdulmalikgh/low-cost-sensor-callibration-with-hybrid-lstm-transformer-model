"""
Add this function to model.py to generate scatter plots.
This function should be called after training models and saves predictions for scatter plots.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def generate_scatter_plots(all_results, all_predictions, output_dir='./charts'):
    """
    Generate scatter plots comparing raw vs calibrated predictions against reference

    Args:
        all_results: dict with structure {sensor: {model: {'test': (r2, rmse, mae)}}}
        all_predictions: dict with structure {sensor: {model: {'y_test': array, 'y_pred': array, 'y_raw': array}}}
        output_dir: directory to save charts
    """

    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 12

    sensors = list(all_predictions.keys())
    model_type = 'lstm_transformer'  # Focus on best model

    # Create figure with 3 rows (sensors) and 2 columns (raw vs calibrated)
    fig, axes = plt.subplots(3, 2, figsize=(20, 18))

    for row_idx, sensor in enumerate(sensors):
        sensor_label = sensor.replace('_PM2.5', '')

        if model_type not in all_predictions[sensor]:
            print(f"Warning: {model_type} not found for {sensor}")
            continue

        preds = all_predictions[sensor][model_type]
        y_test = preds['y_test']
        y_pred = preds['y_pred']
        y_raw = preds['y_raw']

        # Get metrics
        test_metrics = all_results[sensor][model_type]['test']
        cal_r2, cal_rmse, cal_mae = test_metrics[0], test_metrics[1], test_metrics[2]

        # Calculate raw metrics
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        import numpy as np
        raw_r2 = r2_score(y_test, y_raw)
        raw_rmse = np.sqrt(mean_squared_error(y_test, y_raw))
        raw_mae = mean_absolute_error(y_test, y_raw)

        # === LEFT: RAW vs REFERENCE ===
        ax_raw = axes[row_idx, 0]
        ax_raw.scatter(y_test, y_raw, alpha=0.5, s=20, edgecolors='black', linewidth=0.5, color='blue')

        min_val = min(y_test.min(), y_raw.min())
        max_val = max(y_test.max(), y_raw.max())
        ax_raw.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')

        ax_raw.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_raw.set_ylabel('Raw Sensor PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_raw.set_title(f'{sensor_label} - Raw (Uncalibrated)', fontweight='bold', fontsize=16)
        ax_raw.legend(loc='upper left', fontsize=12)
        ax_raw.grid(alpha=0.3)

        # Add metrics
        textstr = f'R² = {raw_r2:.4f}\\nRMSE = {raw_rmse:.2f} µg/m³\\nMAE = {raw_mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax_raw.text(0.05, 0.95, textstr, transform=ax_raw.transAxes, fontsize=12,
                   verticalalignment='top', bbox=props, fontweight='bold')

        # === RIGHT: CALIBRATED vs REFERENCE ===
        ax_cal = axes[row_idx, 1]
        ax_cal.scatter(y_test, y_pred, alpha=0.5, s=20, edgecolors='black', linewidth=0.5, color='green')

        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax_cal.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')

        ax_cal.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_cal.set_ylabel('Calibrated PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_cal.set_title(f'{sensor_label} - Calibrated (LSTM_TRANSFORMER)', fontweight='bold', fontsize=16, color='green')
        ax_cal.legend(loc='upper left', fontsize=12)
        ax_cal.grid(alpha=0.3)

        # Add metrics
        textstr = f'R² = {cal_r2:.4f}\\nRMSE = {cal_rmse:.2f} µg/m³\\nMAE = {cal_mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='lightgreen', alpha=0.8)
        ax_cal.text(0.05, 0.95, textstr, transform=ax_cal.transAxes, fontsize=12,
                   verticalalignment='top', bbox=props, fontweight='bold')

        # Add improvement box
        r2_improve = ((cal_r2 - raw_r2) / abs(raw_r2)) * 100
        rmse_improve = ((raw_rmse - cal_rmse) / raw_rmse) * 100
        mae_improve = ((raw_mae - cal_mae) / raw_mae) * 100

        improve_str = f'Improvement:\\nR²: {r2_improve:+.1f}%\\nRMSE: {rmse_improve:+.1f}%\\nMAE: {mae_improve:+.1f}%'
        props2 = dict(boxstyle='round', facecolor='yellow', alpha=0.8)
        ax_cal.text(0.95, 0.05, improve_str, transform=ax_cal.transAxes, fontsize=12,
                   verticalalignment='bottom', horizontalalignment='right',
                   bbox=props2, fontweight='bold')

    plt.tight_layout()
    output_path = Path(output_dir) / 'raw_vs_calibrated_scatter.png'
    output_path.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"✅ Saved scatter plots: {output_path}")
    plt.close()


# =======================================================================================
# MODIFICATION TO run_calibration_pipeline
# =======================================================================================
# In the run_calibration_pipeline function, after calculating metrics, add this:
#
# # Store predictions for scatter plots
# predictions = {
#     'y_test': y_test_true.flatten() if hasattr(y_test_true, 'flatten') else y_test_true,
#     'y_pred': y_test_pred.flatten() if hasattr(y_test_pred, 'flatten') else y_test_pred,
#     'y_raw': X_test_raw[:, 0] if not is_traditional_ml else X_test_final[:, 0]  # First feature is raw sensor
# }
#
# return model, history, metrics, predictions


# =======================================================================================
# MODIFICATION TO main block
# =======================================================================================
# In the main block, modify to collect predictions:
#
# all_predictions = {}
#
# for sensor in sensors:
#     sensor_results = {}
#     sensor_histories = {}
#     sensor_predictions = {}
#
#     for model_type in model_types:
#         model, history, metrics, predictions = run_calibration_pipeline(data_path, sensor, model_type=model_type)
#         sensor_results[model_type] = metrics
#         sensor_predictions[model_type] = predictions
#         if history is not None:
#             sensor_histories[f"{sensor}_{model_type}"] = history
#
#     all_results[sensor] = sensor_results
#     all_predictions[sensor] = sensor_predictions
#     all_histories.update(sensor_histories)
#
# # Generate scatter plots
# generate_scatter_plots(all_results, all_predictions)


print("="*100)
print("INSTRUCTIONS:")
print("="*100)
print("""
1. Add the generate_scatter_plots() function to model.py

2. Modify run_calibration_pipeline() to return predictions:
   - At the end of the function, before 'return model, history, metrics', add:

   predictions = {
       'y_test': y_test_true.flatten() if hasattr(y_test_true, 'flatten') else y_test_true,
       'y_pred': y_test_pred.flatten() if hasattr(y_test_pred, 'flatten') else y_test_pred,
       'y_raw': X_test_raw[:, 0]  # First feature is raw sensor reading
   }

   return model, history, metrics, predictions

3. In the main block, collect predictions:
   - Initialize: all_predictions = {}
   - For each sensor, add: sensor_predictions = {}
   - When calling pipeline: model, history, metrics, predictions = run_calibration_pipeline(...)
   - Store: sensor_predictions[model_type] = predictions
   - After loop: all_predictions[sensor] = sensor_predictions

4. At the end of main block, call:
   generate_scatter_plots(all_results, all_predictions)

This will create raw vs calibrated scatter plots using actual predictions from your models!
""")