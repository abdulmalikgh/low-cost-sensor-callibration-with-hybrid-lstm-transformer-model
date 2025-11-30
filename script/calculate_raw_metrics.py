import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

def calculate_raw_metrics(data_path: Path, sensors: list):
    """Calculate raw sensor metrics (uncalibrated) for all sensors"""

    print("\n" + "="*80)
    print("RAW SENSOR METRICS (UNCALIBRATED)")
    print("="*80)

    df = pd.read_excel(data_path)
    df = df.dropna(subset=[TARGET_COL]).copy()
    df["RH"] = df["RH"].clip(upper=100)
    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    print(f"Loaded {len(df)} rows after dropping missing targets.\n")

    all_results = []

    for sensor in sensors:
        print(f"\n{'='*80}")
        print(f"SENSOR: {sensor}")
        print(f"{'='*80}")

        # Handle missing values
        if sensor == 'AVO_002_PM2.5':
            df_sensor = df.dropna(subset=[sensor]).reset_index(drop=True)
            print(f"Dropped missing values for {sensor}")
        else:
            df_sensor = df.copy()
            missing_before = int(df_sensor[sensor].isnull().sum())
            df_sensor[sensor] = df_sensor[sensor].interpolate(method="linear").fillna(df_sensor[sensor].median())
            print(f"Imputed {missing_before} missing values for {sensor}")

        # Prepare features
        features = [sensor, 'RH', 'Temp']
        X = df_sensor[features].values
        y = df_sensor[TARGET_COL].values

        # Split data (80/20, same as training)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        # Get raw sensor readings (first column is the sensor value)
        raw_train = X_train[:, 0]
        raw_test = X_test[:, 0]

        # Calculate metrics for TRAIN set
        train_r2 = r2_score(y_train, raw_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, raw_train))
        train_mae = mean_absolute_error(y_train, raw_train)

        # Calculate metrics for TEST set
        test_r2 = r2_score(y_test, raw_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, raw_test))
        test_mae = mean_absolute_error(y_test, raw_test)

        # Calculate metrics for ALL data
        all_raw = X[:, 0]
        all_r2 = r2_score(y, all_raw)
        all_rmse = np.sqrt(mean_squared_error(y, all_raw))
        all_mae = mean_absolute_error(y, all_raw)

        print(f"\nRaw Metrics (Uncalibrated):")
        print(f"{'Set':<10} {'R²':<12} {'RMSE':<12} {'MAE':<12}")
        print(f"{'-'*48}")
        print(f"{'TRAIN':<10} {train_r2:<12.4f} {train_rmse:<12.2f} {train_mae:<12.2f}")
        print(f"{'TEST':<10} {test_r2:<12.4f} {test_rmse:<12.2f} {test_mae:<12.2f}")
        print(f"{'ALL':<10} {all_r2:<12.4f} {all_rmse:<12.2f} {all_mae:<12.2f}")

        all_results.append({
            'sensor': sensor,
            'train_r2': train_r2,
            'train_rmse': train_rmse,
            'train_mae': train_mae,
            'test_r2': test_r2,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'all_r2': all_r2,
            'all_rmse': all_rmse,
            'all_mae': all_mae
        })

    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY - RAW METRICS FOR ALL SENSORS")
    print("="*80)
    print(f"{'Sensor':<20} {'Set':<10} {'R²':<12} {'RMSE':<12} {'MAE':<12}")
    print(f"{'-'*80}")

    for result in all_results:
        sensor_name = result['sensor'].replace('_PM2.5', '')
        print(f"{sensor_name:<20} {'TRAIN':<10} {result['train_r2']:<12.4f} {result['train_rmse']:<12.2f} {result['train_mae']:<12.2f}")
        print(f"{sensor_name:<20} {'TEST':<10} {result['test_r2']:<12.4f} {result['test_rmse']:<12.2f} {result['test_mae']:<12.2f}")
        print(f"{sensor_name:<20} {'ALL':<10} {result['all_r2']:<12.4f} {result['all_rmse']:<12.2f} {result['all_mae']:<12.2f}")
        print(f"{'-'*80}")

    print("\n✅ Raw metrics calculation complete!")
    print("="*80)

    return all_results


if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

    results = calculate_raw_metrics(data_path, sensors)