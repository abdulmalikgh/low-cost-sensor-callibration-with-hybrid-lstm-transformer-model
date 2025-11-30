
# #!/usr/bin/env python3
# """
# Generate Figure 4.18: Predicted vs Observed Scatter Plots for Hybrid Model
# (With textual interpretation and improved panel label positioning)
# """

# import joblib
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib import cm
# from scipy.stats import gaussian_kde
# from pathlib import Path
# from typing import List
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# from sklearn.linear_model import LinearRegression

# plt.rcParams['font.family'] = 'Times New Roman'
# plt.rcParams['font.size'] = 10
# plt.rcParams['axes.labelsize'] = 11
# plt.rcParams['axes.titlesize'] = 12
# plt.rcParams['xtick.labelsize'] = 10
# plt.rcParams['ytick.labelsize'] = 10
# plt.rcParams['legend.fontsize'] = 10
# plt.rcParams['figure.titlesize'] = 14

# SAVE_DIR = Path("./saved_models")


# def create_hybrid_predicted_vs_observed_plot(
#     sensors: List[str] = None,
#     output_path: str = "figure_4_18_hybrid_predicted_vs_observed.png"
# ):
#     if sensors is None:
#         sensors = ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']

#     n_sensors = len(sensors)
#     fig, axes = plt.subplots(1, n_sensors, figsize=(6 * n_sensors, 5))
#     if n_sensors == 1:
#         axes = [axes]

#     panel_labels = ['(a)', '(b)', '(c)']

#     for idx, (sensor, ax) in enumerate(zip(sensors, axes)):
#         artifacts_path = SAVE_DIR / sensor / "lstm_transformer_artifacts.pkl"
#         print(f"Loading artifacts for {sensor} from {artifacts_path}")
#         if not artifacts_path.exists():
#             print(f"⚠️ Missing artifacts for {sensor}")
#             # still set a title and panel label so the subplot is labeled near the sensor name
#             ax.set_title(sensor.replace('_PM2.5', ''), fontweight='bold')
#             ax.text(0.02, 1.02, panel_labels[idx], transform=ax.transAxes,
#                     fontsize=13, fontweight='bold', va='bottom', ha='left',
#                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'),
#                     zorder=100, clip_on=False)
#             ax.text(0.5, 0.5, 'Missing artifacts', transform=ax.transAxes,
#                     ha='center', va='center', fontsize=10, color='gray', alpha=0.8)
#             ax.set_xticks([])
#             ax.set_yticks([])
#             ax.grid(False)
#             continue

#         artifacts = joblib.load(artifacts_path)
#         test_data = artifacts['predictions']['test']
#         y_true = np.array(test_data['y_true'])
#         y_pred = np.array(test_data['y_pred'])

#         mask = np.isfinite(y_true) & np.isfinite(y_pred)
#         y_true, y_pred = y_true[mask], y_pred[mask]

#         # Metrics
#         r2 = r2_score(y_true, y_pred)
#         rmse = np.sqrt(mean_squared_error(y_true, y_pred))
#         mae = mean_absolute_error(y_true, y_pred)
#         bias = float(np.mean(y_pred - y_true))

#         # Linear fit
#         model = LinearRegression().fit(y_true.reshape(-1, 1), y_pred.reshape(-1, 1))
#         slope = float(model.coef_[0][0])
#         intercept = float(model.intercept_[0])

#         # Interpretation
#         print(f"\n--- {sensor} ---")
#         print(f"R²: {r2:.4f}, RMSE: {rmse:.2f} µg/m³, MAE: {mae:.2f} µg/m³")
#         print(f"Mean Bias: {bias:.2f} µg/m³")
#         print(f"Fit Equation: y_pred = {slope:.2f} × y_true + {intercept:.2f}")
#         print(f"Interpretation: The model shows a strong linear relationship (R²={r2:.2f}) "
#               f"with {'slight overestimation' if bias > 0 else 'slight underestimation'} "
#               f"of {abs(bias):.2f} µg/m³ on average. The slope near 1.0 and low error values "
#               f"indicate consistent calibration performance across concentration ranges.")

#         # Density scatter
#         xy = np.vstack([y_true, y_pred])
#         z = gaussian_kde(xy)(xy)
#         idx_sort = z.argsort()
#         y_true_sorted, y_pred_sorted, z_sorted = y_true[idx_sort], y_pred[idx_sort], z[idx_sort]

#         scatter = ax.scatter(
#             y_true_sorted, y_pred_sorted, c=z_sorted, s=20,
#             cmap='viridis', alpha=0.6, edgecolors='none'
#         )

#         fig.colorbar(scatter, ax=ax).set_label('Density', fontsize=10)

#         max_val = max(y_true.max(), y_pred.max())
#         min_val = min(y_true.min(), y_pred.min())
#         x_range = np.linspace(min_val, max_val, 100)

#         ax.plot([min_val, max_val], [min_val, max_val], 'r-', lw=2, label='1:1 Line', zorder=5)
#         ax.plot(x_range, x_range * 1.1, 'r--', lw=1.5, alpha=0.7, label='±10% Error')
#         ax.plot(x_range, x_range * 0.9, 'r--', lw=1.5, alpha=0.7)

#         ax.set_xlabel('Reference PM2.5 (µg/m³)')
#         ax.set_ylabel('Predicted PM2.5 (µg/m³)')
#         ax.set_title(sensor.replace('_PM2.5', ''), fontweight='bold')
#         ax.set_xlim(min_val, max_val)
#         ax.set_ylim(min_val, max_val)

#         # Per-axis formatting: aspect, grid, legend, panel label (near title), and stats box
#         ax.set_aspect('equal', adjustable='box')
#         ax.grid(True, alpha=0.3, linestyle='--')
#         ax.legend(loc='upper left')

#         # Panel label placed near the sensor name/title
#         ax.text(0.02, 1.02, panel_labels[idx], transform=ax.transAxes,
#                 fontsize=13, fontweight='bold', va='bottom', ha='left',
#                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'),
#                 zorder=100, clip_on=False)

#         # Stats box
#         textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.2f}\nMAE = {mae:.2f}'
#         props = dict(boxstyle='round', facecolor='wheat', alpha=0.85)
#         ax.text(0.98, 0.05, textstr, transform=ax.transAxes, fontsize=10,
#                 verticalalignment='bottom', horizontalalignment='right', bbox=props)

#     ax.set_xlabel('Reference PM2.5 (µg/m³)')
#     ax.set_ylabel('Predicted PM2.5 (µg/m³)')
#     ax.set_title(sensor.replace('_PM2.5', ''), fontweight='bold')
#     ax.set_xlim(min_val, max_val)
#     ax.set_ylim(min_val, max_val)

#     # Per-axis formatting: aspect, grid, legend, panel label (near title), and stats box
#     ax.set_aspect('equal', adjustable='box')
#     ax.grid(True, alpha=0.3, linestyle='--')
#     ax.legend(loc='upper left')

#     # Panel label placed near the sensor name/title
#     ax.text(0.02, 1.02, panel_labels[idx], transform=ax.transAxes,
#         fontsize=13, fontweight='bold', va='bottom', ha='left',
#         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'),
#         zorder=100, clip_on=False)

#     # Stats box
#     textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.2f}\nMAE = {mae:.2f}'
#     props = dict(boxstyle='round', facecolor='wheat', alpha=0.85)
#     ax.text(0.98, 0.05, textstr, transform=ax.transAxes, fontsize=10,
#         verticalalignment='bottom', horizontalalignment='right', bbox=props)

#     plt.tight_layout()
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     print(f"\n✅ Saved Figure 4.18 to {output_path}")
#     plt.close()


# if __name__ == "__main__":
#     print("Generating Figure 4.18: Hybrid Model Predicted vs Observed Scatter Plots")
#     print("=" * 70)
#     create_hybrid_predicted_vs_observed_plot()
#     print("=" * 70)
#     print("Done!")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

# Simulated training logs for illustration (replace with actual data if available)
