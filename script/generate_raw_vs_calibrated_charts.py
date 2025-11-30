import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras

# Set style for professional charts
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16

# Constants
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"
SEED = 42

def load_and_prepare_data(data_path, sensor):
    """Load and prepare data (same as in model.py)"""
    df = pd.read_excel(data_path)
    df = df.dropna(subset=[TARGET_COL]).copy()
    df["RH"] = df["RH"].clip(upper=100)
    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    # Prepare features
    cols_to_keep = [sensor, TARGET_COL, "Temp", "RH", DATETIME_COL]
    dfc = df[cols_to_keep].copy()

    # Handle missing values (same as in model.py)
    if sensor == 'AVO_002_PM2.5':
        dfc = dfc.dropna(subset=[sensor]).reset_index(drop=True)
    else:
        missing_before = int(dfc[sensor].isnull().sum())
        dfc[sensor] = dfc[sensor].interpolate(method="linear").fillna(dfc[sensor].median())

    dfc = dfc.bfill().ffill()

    return dfc

def create_sequences(X, seq_length=24):
    """Create sequences for LSTM/Transformer models"""
    seqs = []
    for i in range(len(X)):
        if i < seq_length:
            seq = np.repeat(X[0:1], seq_length, axis=0)
            seq[-i-1:] = X[:i+1]
        else:
            seq = X[i-seq_length+1:i+1]
        seqs.append(seq)
    return np.array(seqs)

def load_saved_model(sensor, model_type='lstm_transformer'):
    """Load saved model from disk"""
    model_path = Path(f'./saved_models/{sensor.lower()}/{model_type}.pkl')

    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return None

    try:
        with open(model_path, 'rb') as f:
            save_data = pickle.load(f)

        if save_data.get('model_saved_separately', False):
            model_file = save_data['model_file']
            if Path(model_file).exists():
                model = keras.models.load_model(model_file)
                print(f"✅ Loaded {model_type.upper()} model for {sensor}")
                return model
            else:
                print(f"❌ Model file not found: {model_file}")
                return None
        else:
            print(f"❌ Model not saved separately")
            return None

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def generate_raw_vs_calibrated_charts(data_path, sensors, model_type='lstm_transformer'):
    """Generate comparison charts for raw vs calibrated predictions using model re-training"""

    print("="*100)
    print("GENERATING RAW vs CALIBRATED COMPARISON CHARTS")
    print("="*100)
    print("Note: Retraining models to generate predictions with scatter plots")
    print("="*100)

    # Import model building function
    from model import build_hybrid_lstm_transformer_model

    # Create figure with 3 rows (sensors) and 2 columns (raw vs calibrated)
    fig, axes = plt.subplots(3, 2, figsize=(20, 18))

    for row_idx, sensor in enumerate(sensors):
        sensor_label = sensor.replace('_PM2.5', '')
        print(f"\nProcessing {sensor_label}...")

        # Load and prepare data
        dfc = load_and_prepare_data(data_path, sensor)

        # Prepare features
        features = [sensor, 'RH', 'Temp']
        X = dfc[features].values
        y = dfc[TARGET_COL].values

        # Split (same as in model.py)
        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        # === RAW SENSOR PREDICTIONS (LEFT COLUMN) ===
        ax_raw = axes[row_idx, 0]

        # Raw sensor readings from test set
        raw_sensor_test = X_test_raw[:, 0]  # First feature is sensor reading

        # Calculate metrics
        raw_r2 = r2_score(y_test_raw, raw_sensor_test)
        raw_rmse = np.sqrt(mean_squared_error(y_test_raw, raw_sensor_test))
        raw_mae = mean_absolute_error(y_test_raw, raw_sensor_test)

        # Plot raw predictions
        ax_raw.scatter(y_test_raw, raw_sensor_test, alpha=0.5, s=20, edgecolors='black', linewidth=0.5)

        # Add 1:1 line
        min_val = min(y_test_raw.min(), raw_sensor_test.min())
        max_val = max(y_test_raw.max(), raw_sensor_test.max())
        ax_raw.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')

        ax_raw.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_raw.set_ylabel('Raw Sensor PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_raw.set_title(f'{sensor_label} - Raw (Uncalibrated)', fontweight='bold', fontsize=16)
        ax_raw.legend(loc='upper left', fontsize=12)
        ax_raw.grid(alpha=0.3)

        # Add metrics text box
        textstr = f'R² = {raw_r2:.4f}\nRMSE = {raw_rmse:.2f} µg/m³\nMAE = {raw_mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax_raw.text(0.05, 0.95, textstr, transform=ax_raw.transAxes, fontsize=12,
                   verticalalignment='top', bbox=props, fontweight='bold')

        # === CALIBRATED PREDICTIONS (RIGHT COLUMN) ===
        ax_cal = axes[row_idx, 1]

        print(f"  Training quick model for {sensor_label}...")

        # Prepare data for deep learning model
        scaler_X = RobustScaler().fit(X_train_raw)
        scaler_y = RobustScaler().fit(y_train_raw.reshape(-1, 1))

        X_train_scaled = scaler_X.transform(X_train_raw)
        X_test_scaled = scaler_X.transform(X_test_raw)

        y_train_scaled = scaler_y.transform(y_train_raw.reshape(-1, 1))

        # Create sequences
        X_train_seq = create_sequences(X_train_scaled, seq_length=24)
        X_test_seq = create_sequences(X_test_scaled, seq_length=24)

        # Build and train model quickly
        model = build_hybrid_lstm_transformer_model(X_train_seq.shape[1:])

        # Train with fewer epochs for speed
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, min_delta=1e-5, monitor="loss")
        ]

        model.fit(
            X_train_seq, y_train_scaled,
            epochs=50,  # Fewer epochs for speed
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )

        # Predict
        y_test_pred_scaled = model.predict(X_test_seq, verbose=0)
        y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled).flatten()

        # Calculate metrics
        cal_r2 = r2_score(y_test_raw, y_test_pred)
        cal_rmse = np.sqrt(mean_squared_error(y_test_raw, y_test_pred))
        cal_mae = mean_absolute_error(y_test_raw, y_test_pred)

        # Plot calibrated predictions
        ax_cal.scatter(y_test_raw, y_test_pred, alpha=0.5, s=20,
                      edgecolors='black', linewidth=0.5, color='green')

        # Add 1:1 line
        min_val = min(y_test_raw.min(), y_test_pred.min())
        max_val = max(y_test_raw.max(), y_test_pred.max())
        ax_cal.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')

        ax_cal.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_cal.set_ylabel('Calibrated PM2.5 (µg/m³)', fontweight='bold', fontsize=14)
        ax_cal.set_title(f'{sensor_label} - Calibrated (LSTM_TRANSFORMER)',
                       fontweight='bold', fontsize=16, color='green')
        ax_cal.legend(loc='upper left', fontsize=12)
        ax_cal.grid(alpha=0.3)

        # Add metrics text box
        textstr = f'R² = {cal_r2:.4f}\nRMSE = {cal_rmse:.2f} µg/m³\nMAE = {cal_mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='lightgreen', alpha=0.8)
        ax_cal.text(0.05, 0.95, textstr, transform=ax_cal.transAxes, fontsize=12,
                   verticalalignment='top', bbox=props, fontweight='bold')

        # Add improvement text
        r2_improve = ((cal_r2 - raw_r2) / abs(raw_r2)) * 100
        rmse_improve = ((raw_rmse - cal_rmse) / raw_rmse) * 100
        mae_improve = ((raw_mae - cal_mae) / raw_mae) * 100

        improve_str = f'Improvement:\nR²: {r2_improve:+.1f}%\nRMSE: {rmse_improve:+.1f}%\nMAE: {mae_improve:+.1f}%'
        props2 = dict(boxstyle='round', facecolor='yellow', alpha=0.8)
        ax_cal.text(0.95, 0.05, improve_str, transform=ax_cal.transAxes, fontsize=12,
                   verticalalignment='bottom', horizontalalignment='right',
                   bbox=props2, fontweight='bold')

        print(f"  Raw:        R²={raw_r2:.4f}, RMSE={raw_rmse:.2f}, MAE={raw_mae:.2f}")
        print(f"  Calibrated: R²={cal_r2:.4f}, RMSE={cal_rmse:.2f}, MAE={cal_mae:.2f}")
        print(f"  Improvement: R²={r2_improve:+.1f}%, RMSE={rmse_improve:+.1f}%, MAE={mae_improve:+.1f}%")

    plt.tight_layout()
    output_file = Path('./charts/raw_vs_calibrated_comparison.png')
    output_file.parent.mkdir(exist_ok=True)
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"\n✅ Saved: {output_file}")
    plt.close()

    return output_file

if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

    print("\n" + "="*100)
    print("RAW vs CALIBRATED SCATTER PLOT COMPARISON")
    print("="*100)
    print("Generating scatter plots showing:")
    print("  - LEFT: Raw sensor vs Reference")
    print("  - RIGHT: Calibrated predictions vs Reference")
    print("="*100)

    output_file = generate_raw_vs_calibrated_charts(data_path, sensors, model_type='lstm_transformer')

    print("\n" + "="*100)
    print("✅ CHART GENERATION COMPLETE!")
    print("="*100)
    print(f"📁 Check: {output_file}")
    print("="*100)