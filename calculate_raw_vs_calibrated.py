import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load the data
data_path = Path('./data/afriset_12_months_data.xlsx')
df = pd.read_excel(data_path)

# Target column
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

# Clean and prepare data
df = df.dropna(subset=[TARGET_COL]).copy()
df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
df = df.sort_values(DATETIME_COL).reset_index(drop=True)

# Define sensors
sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

# Calculate raw (uncalibrated) metrics for each sensor
print('='*100)
print('RAW (UNCALIBRATED) SENSOR PERFORMANCE vs REFERENCE')
print('='*100)

raw_metrics = {}

for sensor in sensors:
    sensor_label = sensor.replace('_PM2.5', '')

    # Get raw sensor readings and reference values (no missing values for both)
    valid_data = df[[sensor, TARGET_COL]].dropna()

    if len(valid_data) == 0:
        print(f'\n{sensor_label}: No valid data')
        continue

    raw_sensor = valid_data[sensor].values
    reference = valid_data[TARGET_COL].values

    # Calculate metrics
    r2 = r2_score(reference, raw_sensor)
    rmse = np.sqrt(mean_squared_error(reference, raw_sensor))
    mae = mean_absolute_error(reference, raw_sensor)

    raw_metrics[sensor] = {
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'n_samples': len(valid_data)
    }

    print(f'\n{sensor_label}:')
    print(f'  R²:   {r2:.4f}')
    print(f'  RMSE: {rmse:.2f} µg/m³')
    print(f'  MAE:  {mae:.2f} µg/m³')
    print(f'  Samples: {len(valid_data):,}')

# Load calibrated results
with open('saved_results/all_results_20250930_030400.pkl', 'rb') as f:
    data = pickle.load(f)

all_results = data['all_results']

print('\n' + '='*100)
print('CALIBRATED MODEL PERFORMANCE (LSTM_TRANSFORMER)')
print('='*100)

calibrated_metrics = {}

for sensor in sensors:
    sensor_label = sensor.replace('_PM2.5', '')

    # Get LSTM_TRANSFORMER test metrics
    hybrid_metrics = all_results[sensor]['lstm_transformer']['test']
    r2, rmse, mae = hybrid_metrics[0], hybrid_metrics[1], hybrid_metrics[2]

    calibrated_metrics[sensor] = {
        'r2': r2,
        'rmse': rmse,
        'mae': mae
    }

    print(f'\n{sensor_label}:')
    print(f'  R²:   {r2:.4f}')
    print(f'  RMSE: {rmse:.2f} µg/m³')
    print(f'  MAE:  {mae:.2f} µg/m³')

# Calculate improvements
print('\n' + '='*100)
print('IMPROVEMENT: CALIBRATED vs RAW SENSOR')
print('='*100)

for sensor in sensors:
    sensor_label = sensor.replace('_PM2.5', '')

    raw = raw_metrics[sensor]
    calibrated = calibrated_metrics[sensor]

    # Calculate percentage improvements
    r2_improvement = ((calibrated['r2'] - raw['r2']) / abs(raw['r2'])) * 100 if raw['r2'] != 0 else float('inf')
    rmse_reduction = ((raw['rmse'] - calibrated['rmse']) / raw['rmse']) * 100
    mae_reduction = ((raw['mae'] - calibrated['mae']) / raw['mae']) * 100

    print(f'\n{sensor_label}:')
    print('-'*100)
    print(f'  {"Metric":<15} {"Raw":<15} {"Calibrated":<15} {"Improvement":<20}')
    print('-'*100)
    print(f'  {"R²":<15} {raw["r2"]:<15.4f} {calibrated["r2"]:<15.4f} {r2_improvement:>+18.2f}%')
    print(f'  {"RMSE (µg/m³)":<15} {raw["rmse"]:<15.2f} {calibrated["rmse"]:<15.2f} {rmse_reduction:>+18.2f}%')
    print(f'  {"MAE (µg/m³)":<15} {raw["mae"]:<15.2f} {calibrated["mae"]:<15.2f} {mae_reduction:>+18.2f}%')

# Overall summary
print('\n' + '='*100)
print('AVERAGE IMPROVEMENT ACROSS ALL SENSORS')
print('='*100)

avg_r2_raw = np.mean([raw_metrics[s]['r2'] for s in sensors])
avg_rmse_raw = np.mean([raw_metrics[s]['rmse'] for s in sensors])
avg_mae_raw = np.mean([raw_metrics[s]['mae'] for s in sensors])

avg_r2_calibrated = np.mean([calibrated_metrics[s]['r2'] for s in sensors])
avg_rmse_calibrated = np.mean([calibrated_metrics[s]['rmse'] for s in sensors])
avg_mae_calibrated = np.mean([calibrated_metrics[s]['mae'] for s in sensors])

avg_r2_improvement = ((avg_r2_calibrated - avg_r2_raw) / abs(avg_r2_raw)) * 100
avg_rmse_reduction = ((avg_rmse_raw - avg_rmse_calibrated) / avg_rmse_raw) * 100
avg_mae_reduction = ((avg_mae_raw - avg_mae_calibrated) / avg_mae_raw) * 100

print(f'\n{"Metric":<15} {"Raw (Avg)":<15} {"Calibrated (Avg)":<20} {"Improvement":<20}')
print('-'*100)
print(f'{"R²":<15} {avg_r2_raw:<15.4f} {avg_r2_calibrated:<20.4f} {avg_r2_improvement:>+18.2f}%')
print(f'{"RMSE (µg/m³)":<15} {avg_rmse_raw:<15.2f} {avg_rmse_calibrated:<20.2f} {avg_rmse_reduction:>+18.2f}%')
print(f'{"MAE (µg/m³)":<15} {avg_mae_raw:<15.2f} {avg_mae_calibrated:<20.2f} {avg_mae_reduction:>+18.2f}%')

print('\n' + '='*100)
print('KEY TAKEAWAY FOR THESIS DEFENSE')
print('='*100)
print(f'\nThe LSTM_TRANSFORMER calibration model improves low-cost sensor accuracy by:')
print(f'  • R² improvement:   {avg_r2_improvement:>+.1f}%')
print(f'  • RMSE reduction:   {avg_rmse_reduction:>+.1f}%')
print(f'  • MAE reduction:    {avg_mae_reduction:>+.1f}%')
print(f'\nThis demonstrates the critical importance of calibration for low-cost air quality sensors!')
print('='*100)