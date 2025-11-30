import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style for professional charts
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16

TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

# Load data
data_path = Path('./data/afriset_12_months_data.xlsx')
df = pd.read_excel(data_path)
df = df.dropna(subset=[TARGET_COL]).copy()
df["RH"] = df["RH"].clip(upper=100)
df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
df = df.sort_values(DATETIME_COL).reset_index(drop=True)

# Load calibrated results
with open('saved_results/all_results_20250930_030400.pkl', 'rb') as f:
    data = pickle.load(f)
all_results = data['all_results']

sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

print("="*100)
print("GENERATING RAW vs CALIBRATED SCATTER PLOTS")
print("="*100)
print("Using simple Linear Regression for calibrated model (fast)")
print("="*100)

# Create figure
fig, axes = plt.subplots(3, 2, figsize=(20, 18))

for row_idx, sensor in enumerate(sensors):
    sensor_label = sensor.replace('_PM2.5', '')
    print(f"\nProcessing {sensor_label}...")

    # Prepare data
    cols_to_keep = [sensor, TARGET_COL, "Temp", "RH"]
    dfc = df[cols_to_keep].copy()

    # Handle missing values
    if sensor == 'AVO_002_PM2.5':
        dfc = dfc.dropna(subset=[sensor]).reset_index(drop=True)
    else:
        dfc[sensor] = dfc[sensor].interpolate(method="linear").fillna(dfc[sensor].median())
    dfc = dfc.bfill().ffill()

    # Features
    features = [sensor, 'RH', 'Temp']
    X = dfc[features].values
    y = dfc[TARGET_COL].values

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # === RAW (LEFT) ===
    ax_raw = axes[row_idx, 0]
    raw_sensor = X_test[:, 0]

    raw_r2 = r2_score(y_test, raw_sensor)
    raw_rmse = np.sqrt(mean_squared_error(y_test, raw_sensor))
    raw_mae = mean_absolute_error(y_test, raw_sensor)

    ax_raw.scatter(y_test, raw_sensor, alpha=0.5, s=20, edgecolors='black', linewidth=0.5)
    min_val, max_val = min(y_test.min(), raw_sensor.min()), max(y_test.max(), raw_sensor.max())
    ax_raw.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')
    ax_raw.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold')
    ax_raw.set_ylabel('Raw Sensor PM2.5 (µg/m³)', fontweight='bold')
    ax_raw.set_title(f'{sensor_label} - Raw (Uncalibrated)', fontweight='bold', fontsize=16)
    ax_raw.legend(loc='upper left', fontsize=12)
    ax_raw.grid(alpha=0.3)

    textstr = f'R² = {raw_r2:.4f}\nRMSE = {raw_rmse:.2f} µg/m³\nMAE = {raw_mae:.2f} µg/m³'
    ax_raw.text(0.05, 0.95, textstr, transform=ax_raw.transAxes, fontsize=12,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontweight='bold')

    # === CALIBRATED (RIGHT) ===
    ax_cal = axes[row_idx, 1]

    # Train simple Linear Regression model
    scaler = RobustScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    cal_r2 = r2_score(y_test, y_pred)
    cal_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    cal_mae = mean_absolute_error(y_test, y_pred)

    ax_cal.scatter(y_test, y_pred, alpha=0.5, s=20, edgecolors='black', linewidth=0.5, color='green')
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax_cal.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')
    ax_cal.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold')
    ax_cal.set_ylabel('Calibrated PM2.5 (µg/m³)', fontweight='bold')
    ax_cal.set_title(f'{sensor_label} - Calibrated (Linear Regression)', fontweight='bold', fontsize=16, color='green')
    ax_cal.legend(loc='upper left', fontsize=12)
    ax_cal.grid(alpha=0.3)

    textstr = f'R² = {cal_r2:.4f}\nRMSE = {cal_rmse:.2f} µg/m³\nMAE = {cal_mae:.2f} µg/m³'
    ax_cal.text(0.05, 0.95, textstr, transform=ax_cal.transAxes, fontsize=12,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8), fontweight='bold')

    # Improvement
    r2_improve = ((cal_r2 - raw_r2) / abs(raw_r2)) * 100
    rmse_improve = ((raw_rmse - cal_rmse) / raw_rmse) * 100
    mae_improve = ((raw_mae - cal_mae) / raw_mae) * 100

    improve_str = f'Improvement:\nR²: {r2_improve:+.1f}%\nRMSE: {rmse_improve:+.1f}%\nMAE: {mae_improve:+.1f}%'
    ax_cal.text(0.95, 0.05, improve_str, transform=ax_cal.transAxes, fontsize=12,
               verticalalignment='bottom', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8), fontweight='bold')

    print(f"  Raw:        R²={raw_r2:.4f}, RMSE={raw_rmse:.2f}, MAE={raw_mae:.2f}")
    print(f"  Calibrated: R²={cal_r2:.4f}, RMSE={cal_rmse:.2f}, MAE={cal_mae:.2f}")
    print(f"  Improvement: {r2_improve:+.1f}%, {rmse_improve:+.1f}%, {mae_improve:+.1f}%")

plt.tight_layout()
output_file = Path('./charts/raw_vs_calibrated_scatter.png')
output_file.parent.mkdir(exist_ok=True)
plt.savefig(output_file, bbox_inches='tight', dpi=300)
print(f"\n✅ Saved: {output_file}")
plt.close()

print("\n" + "="*100)
print("✅ CHART COMPLETE!")
print("="*100)