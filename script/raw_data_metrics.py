import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_excel("./data/afriset_12_months_data.xlsx")

TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

# Clean data
df = df.dropna(subset=[TARGET_COL]).copy()
df["RH"] = df["RH"].clip(upper=100)
df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
df = df.sort_values(DATETIME_COL).reset_index(drop=True)

# Sensor names
sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

print("\n" + "="*80)
print("RAW SENSOR METRICS (UNCALIBRATED)")
print("="*80)
print(f"Loaded {len(df)} rows\n")

# Loop through sensors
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

    # Extract values
    y_true = df_sensor[TARGET_COL].values  # Reference
    y_pred = df_sensor[sensor].values      # Raw sensor

    # Split into train/test (80/20)
    X_dummy = np.arange(len(y_true)).reshape(-1, 1)
    _, _, y_true_train, y_true_test = train_test_split(X_dummy, y_true, test_size=0.2, shuffle=False)
    _, _, y_pred_train, y_pred_test = train_test_split(X_dummy, y_pred, test_size=0.2, shuffle=False)

    # Calculate metrics for TRAIN
    train_r2 = r2_score(y_true_train, y_pred_train)
    train_rmse = np.sqrt(mean_squared_error(y_true_train, y_pred_train))
    train_mae = mean_absolute_error(y_true_train, y_pred_train)

    # Calculate metrics for TEST
    test_r2 = r2_score(y_true_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_true_test, y_pred_test))
    test_mae = mean_absolute_error(y_true_test, y_pred_test)

    # Calculate metrics for ALL
    all_r2 = r2_score(y_true, y_pred)
    all_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    all_mae = mean_absolute_error(y_true, y_pred)

    # Print results
    print(f"\nRaw Metrics:")
    print(f"{'Set':<10} {'R²':<12} {'RMSE':<12} {'MAE':<12}")
    print(f"{'-'*48}")
    print(f"{'TRAIN':<10} {train_r2:<12.4f} {train_rmse:<12.2f} {train_mae:<12.2f}")
    print(f"{'TEST':<10} {test_r2:<12.4f} {test_rmse:<12.2f} {test_mae:<12.2f}")
    print(f"{'ALL':<10} {all_r2:<12.4f} {all_rmse:<12.2f} {all_mae:<12.2f}")

print("\n" + "="*80)
print("✅ DONE!")
print("="*80)