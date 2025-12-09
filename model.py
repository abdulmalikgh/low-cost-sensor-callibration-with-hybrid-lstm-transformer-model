import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Literal
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression as MLR
import xgboost as xgb

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
SEED = 42

# Set seeds for reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.experimental.enable_op_determinism()

# ============================================================================
# SCATTER PLOT GENERATION
# ============================================================================
def generate_scatter_plots(all_results, all_predictions, output_dir='./charts'):
    """
    Generate scatter plots comparing raw vs calibrated predictions against reference

    Args:
        all_results: dict with structure {sensor: {model: {'test': (r2, rmse, mae)}}}
        all_predictions: dict with structure {sensor: {model: {'y_test': array, 'y_pred': array, 'y_raw': array}}}
        output_dir: directory to save charts
    """

    print("\n" + "="*100)
    print("GENERATING SCATTER PLOTS: RAW vs CALIBRATED")
    print("="*100)

    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 18
    plt.rcParams['axes.labelsize'] = 24
    plt.rcParams['axes.titlesize'] = 28

    sensors = list(all_predictions.keys())
    model_type = 'lstm_transformer'  # Focus on best model

    # Create figure with 3 rows (sensors) and 2 columns (raw vs calibrated)
    # Same size as all_models_comparison chart
    fig, axes = plt.subplots(3, 2, figsize=(48, 36))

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
        raw_r2 = r2_score(y_test, y_raw)
        raw_rmse = np.sqrt(mean_squared_error(y_test, y_raw))
        raw_mae = mean_absolute_error(y_test, y_raw)

        # === LEFT: RAW vs REFERENCE ===
        ax_raw = axes[row_idx, 0]
        ax_raw.scatter(y_test, y_raw, alpha=0.5, s=60, edgecolors='black', linewidth=1.5, color='blue')

        min_val = min(y_test.min(), y_raw.min())
        max_val = max(y_test.max(), y_raw.max())
        ax_raw.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=4, label='1:1 Line')

        ax_raw.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold', fontsize=24)
        ax_raw.set_ylabel('Raw Sensor PM2.5 (µg/m³)', fontweight='bold', fontsize=24)
        ax_raw.set_title(f'{sensor_label} - Raw (Uncalibrated)', fontweight='bold', fontsize=28)
        ax_raw.legend(loc='upper left', fontsize=22, frameon=True, edgecolor='black', fancybox=True)
        ax_raw.grid(alpha=0.3, linewidth=1.5)
        ax_raw.tick_params(axis='both', labelsize=20, width=2.5)

        # Add metrics
        textstr = f'R² = {raw_r2:.4f}\nRMSE = {raw_rmse:.2f} µg/m³\nMAE = {raw_mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=2)
        ax_raw.text(0.05, 0.95, textstr, transform=ax_raw.transAxes, fontsize=22,
                   verticalalignment='top', bbox=props, fontweight='bold')

        # === RIGHT: CALIBRATED vs REFERENCE ===
        ax_cal = axes[row_idx, 1]
        ax_cal.scatter(y_test, y_pred, alpha=0.5, s=60, edgecolors='black', linewidth=1.5, color='green')

        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax_cal.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=4, label='1:1 Line')

        ax_cal.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold', fontsize=24)
        ax_cal.set_ylabel('Calibrated PM2.5 (µg/m³)', fontweight='bold', fontsize=24)
        ax_cal.set_title(f'{sensor_label} - Calibrated (LSTM_TRANSFORMER)', fontweight='bold', fontsize=28, color='green')
        ax_cal.legend(loc='upper left', fontsize=22, frameon=True, edgecolor='black', fancybox=True)
        ax_cal.grid(alpha=0.3, linewidth=1.5)
        ax_cal.tick_params(axis='both', labelsize=20, width=2.5)

        # Add metrics
        textstr = f'R² = {cal_r2:.4f}\nRMSE = {cal_rmse:.2f} µg/m³\nMAE = {cal_mae:.2f} µg/m³'
        props = dict(boxstyle='round', facecolor='lightgreen', alpha=0.9, edgecolor='black', linewidth=2)
        ax_cal.text(0.05, 0.95, textstr, transform=ax_cal.transAxes, fontsize=22,
                   verticalalignment='top', bbox=props, fontweight='bold')

        # Add improvement box
        r2_improve = ((cal_r2 - raw_r2) / abs(raw_r2)) * 100
        rmse_improve = ((raw_rmse - cal_rmse) / raw_rmse) * 100
        mae_improve = ((raw_mae - cal_mae) / raw_mae) * 100

        improve_str = f'Improvement:\nR²: {r2_improve:+.1f}%\nRMSE: {rmse_improve:+.1f}%\nMAE: {mae_improve:+.1f}%'
        props2 = dict(boxstyle='round', facecolor='yellow', alpha=0.9, edgecolor='black', linewidth=2)
        ax_cal.text(0.95, 0.05, improve_str, transform=ax_cal.transAxes, fontsize=22,
                   verticalalignment='bottom', horizontalalignment='right',
                   bbox=props2, fontweight='bold')

        print(f"  {sensor_label}: Raw R²={raw_r2:.4f} → Calibrated R²={cal_r2:.4f} (Improvement: {r2_improve:+.1f}%)")

    plt.tight_layout()
    output_path = Path(output_dir) / 'raw_vs_calibrated_scatter.png'
    output_path.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"\n✅ Saved scatter plots: {output_path}")
    plt.close()

# ============================================================================
# REGIME-BASED CALIBRATOR
# ============================================================================
class RegimeBasedCalibrator:
    """Different models for different pollution/seasonal regimes"""

    def __init__(self, n_regimes=3):
        self.n_regimes = n_regimes
        self.regime_models = {}
        self.regime_classifier = None
        self.regime_thresholds = None

    def identify_regimes(self, X, y):
        """Identify regimes using GMM"""
        gmm = GaussianMixture(n_components=self.n_regimes, random_state=SEED)
        data_for_clustering = np.column_stack([X[:, 0], y])
        regime_labels = gmm.fit_predict(data_for_clustering)

        regime_stats = {}
        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            regime_stats[regime] = {
                'mean_pm25': y[mask].mean(),
                'std_pm25': y[mask].std(),
                'count': mask.sum(),
                'label': self._get_regime_name(y[mask].mean())
            }

        return regime_labels, regime_stats

    def _get_regime_name(self, mean_pm25):
        if mean_pm25 < 15:
            return "Clean"
        elif mean_pm25 < 35:
            return "Moderate"
        else:
            return "Polluted"

    def fit(self, X, y):
        regime_labels, self.regime_stats = self.identify_regimes(X, y)
        print(f"\nIdentified {self.n_regimes} regimes:")
        for regime, stats in self.regime_stats.items():
            print(f"  Regime {regime} ({stats['label']}): Mean PM2.5={stats['mean_pm25']:.1f}, Samples={stats['count']}")

        self.regime_classifier = RandomForestClassifier(n_estimators=50, random_state=SEED)
        self.regime_classifier.fit(X, regime_labels)

        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            if mask.sum() > 10:
                X_regime = X[mask]
                y_regime = y[mask]
                model = LinearRegression() if self.regime_stats[regime]['label'] == "Clean" else RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=SEED
                )
                model.fit(X_regime, y_regime)
                self.regime_models[regime] = model
        return self

    def predict(self, X):
        regimes = self.regime_classifier.predict(X)
        predictions = np.zeros(len(X))
        for regime in self.regime_models.keys():
            mask = regimes == regime
            if mask.sum() > 0:
                predictions[mask] = self.regime_models[regime].predict(X[mask])
        return predictions


# ============================================================================
# DATA LOADING & FEATURE CREATION
# ============================================================================
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"
BATCH_SIZE = 32

def load_and_clean(data_path: Path) -> pd.DataFrame:
    df = pd.read_excel(data_path)
    required = [TARGET_COL, "RH", "Temp", DATETIME_COL]
    for c in required:
        if c not in df.columns:
            raise KeyError(f"Required column '{c}' missing from input file")
    df = df.dropna(subset=[TARGET_COL]).copy()
    df["RH"] = df["RH"].clip(upper=100)
    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)
    print(f"Loaded {len(df)} rows after dropping missing targets.")
    return df

def create_features(df: pd.DataFrame, sensor: str) -> Tuple[pd.DataFrame, List[str]]:
    cols_to_keep = [sensor, TARGET_COL, "Temp", "RH", DATETIME_COL]
    for c in cols_to_keep:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' missing for create_features")
    df = df[cols_to_keep].copy()

    missing_before = int(df[sensor].isnull().sum())
    if sensor == 'AVO_002_PM2.5':
        df = df.dropna(subset=[sensor]).reset_index(drop=True)
        print(f"Dropped {missing_before} missing values for {sensor}")
    else:
        df[sensor] = df[sensor].interpolate(method="linear").fillna(df[sensor].median())
        print(f"Imputed {missing_before} missing values for {sensor}")
    df = df.bfill().ffill()

    selected_features = [sensor, 'RH', "Temp"]
    print(f"Created {len(selected_features)} basic features (the winning approach!).")
    return df, selected_features

# ============================================================================
# MODEL BUILDING
# ============================================================================
def build_lstm_model(input_shape: tuple) -> keras.Model:
    model = keras.Sequential([
        layers.LSTM(128, input_shape=input_shape),
        layers.Dropout(0.4),
        layers.Dense(1)
    ])
    model.compile(loss="mse", optimizer="adam")
    return model

def build_transformer_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(model_dim)(inputs)
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim, dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-2)(x + attn_out)
        ffn = layers.Dense(model_dim * 8, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-3)(x + ffn)
    x = x[:, -1, :]
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model

# def build_hybrid_lstm_transformer_model(input_shape: tuple) -> keras.Model:
#     inputs = keras.Input(shape=input_shape)
#     t = inputs
#     for _ in range(2):
#         res = layers.LayerNormalization(epsilon=1e-6)(t)
#         attn = layers.MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.25)(res, res)
#         t = attn + t
#     t = layers.GlobalAveragePooling1D()(t)
#     l = layers.LSTM(64, return_sequences=True)(inputs)
#     l = layers.LSTM(32)(l)
#     combined = layers.concatenate([t, l])
#     x = layers.Dense(32, activation="relu")(combined)
#     x = layers.Dropout(0.2)(x)
#     outputs = layers.Dense(1)(x)
#     model = keras.Model(inputs, outputs)
#     model.compile(loss="mse", optimizer="adam")
#     return model
def build_hybrid_lstm_transformer_model(input_shape: tuple,
                                               model_dim: int = 32,
                                               num_heads: int = 4,
                                               num_layers: int = 2,
                                               lstm_units: int = 64,
                                               dropout: float = 0.1) -> keras.Model:
    """
    Improved hybrid Transformer-LSTM model for time-series regression.
    Combines Transformer encoder output with a bidirectional LSTM and concatenates their outputs.

    Args:
        input_shape: tuple -> (sequence_length, num_features)
        model_dim: int -> dimensionality of the internal representation for Transformer
        num_heads: int -> number of attention heads in Transformer
        num_layers: int -> number of Transformer encoder layers
        lstm_units: int -> number of units in the LSTM layer
        dropout: float -> dropout rate

    Returns:
        Compiled keras.Model for regression.
    """
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)

    # Transformer Branch
    x = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    x = x + position_embedding

    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn = layers.Dense(model_dim * 8, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)

    transformer_out = x[:, -1, :]  # Take the last time step (batch_size, model_dim)

    # LSTM Branch
    lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)  # (batch_size, 2 * lstm_units)

    # Concatenate Transformer and LSTM outputs
    combined = layers.Concatenate()([transformer_out, lstm_out])
    combined = layers.Dropout(dropout)(combined)
    combined = layers.Dense(model_dim, activation="relu")(combined)

    # Final dense layer for regression
    outputs = layers.Dense(1)(combined)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse")
    return model

def build_cnn_model(input_shape: tuple) -> tf.keras.Model:
    model = Sequential([
        layers.Input(shape=input_shape),
        layers.Permute((2, 1)),
        layers.Conv1D(filters=64, kernel_size=2),
        layers.ReLU(),
        layers.Flatten(),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def build_cnn_lstm_hybrid_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 1, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    t = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    t = t + position_embedding
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(t, t)
        t = layers.LayerNormalization(epsilon=1e-6)(t + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(t)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        t = layers.LayerNormalization(epsilon=1e-6)(t + ffn)
    t = layers.GlobalAveragePooling1D()(t)
    l = layers.LSTM(64, return_sequences=True)(inputs)
    l = layers.LSTM(32)(l)
    combined = layers.concatenate([t, l])
    x = layers.Dense(32, activation="relu")(combined)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.01), loss="mse", metrics=['mae'])
    return model

# ============================================================================
# TRADITIONAL ML MODELS
# ============================================================================
def build_random_forest_model():
    return RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=1)

def build_svm_model():
    return SVR(kernel='rbf', C=1.0, gamma='scale')

def build_mlr_model():
    return MLR()

def build_xgboost_model():
    return xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.4, random_state=SEED, n_jobs=1)

def run_calibration_pipeline(
    data_path: Path,
    sensor: str,
    model_type: Literal[
        "lstm", "transformer", "lstm_transformer",
        "cnn", "cnn_lstm", "rf", "svm", "mlr", "xgboost", "lstm_xgb"
    ] = "lstm_transformer"
):
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)

    X = dfc[features].values
    y = dfc[TARGET_COL].values

    # === Split BEFORE scaling to avoid data leakage ===
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, shuffle=False)

    # === Identify regimes in training data ===
    temp_regime_model = RegimeBasedCalibrator(n_regimes=3)
    regime_labels, regime_stats = temp_regime_model.identify_regimes(X_train_raw, y_train_raw)

    print(f"\nRegime-based splitting for {model_type.upper()} model:")
    for regime, stats in regime_stats.items():
        print(f"  Regime {regime} ({stats['label']}): Mean PM2.5={stats['mean_pm25']:.1f}, Samples={stats['count']}")

    # === Stratified regime-based split ===
    train_indices, val_indices = [], []
    for regime in range(3):
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        if len(regime_indices) > 10:
            split_idx = int(len(regime_indices) * 0.8)
            train_indices.extend(regime_indices[:split_idx])
            val_indices.extend(regime_indices[split_idx:])
        else:
            train_indices.extend(regime_indices)

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)

    X_train_split, X_val_split = X_train_raw[train_indices], X_train_raw[val_indices]
    y_train_split, y_val_split = y_train_raw[train_indices], y_train_raw[val_indices]

    print(f"Regime-based split: Train={len(train_indices)}, Val={len(val_indices)}")

    # === Scaling ===
    scaler_X = RobustScaler().fit(X_train_split)
    scaler_y = RobustScaler().fit(y_train_split.reshape(-1, 1))

    X_train_scaled = scaler_X.transform(X_train_split)
    X_val_scaled = scaler_X.transform(X_val_split)
    X_test_scaled = scaler_X.transform(X_test_raw)

    y_train_scaled = scaler_y.transform(y_train_split.reshape(-1, 1))
    y_val_scaled = scaler_y.transform(y_val_split.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1))

    is_traditional_ml = model_type in ["rf", "svm", "mlr", "xgboost"]
    is_lstm_xgb_hybrid = model_type == "lstm_xgb"

    # === Traditional ML models ===
    if is_traditional_ml:
        X_train_final, X_val_final, X_test_final = X_train_scaled, X_val_scaled, X_test_scaled
        y_train_final, y_val_final, y_test_final = y_train_split, y_val_split, y_test_raw

        if model_type == "rf":
            model = build_random_forest_model()
        elif model_type == "svm":
            model = build_svm_model()
        elif model_type == "mlr":
            model = build_mlr_model()
        elif model_type == "xgboost":
            model = build_xgboost_model()

        model.fit(X_train_final, y_train_final)

        y_train_pred = model.predict(X_train_final)
        y_val_pred = model.predict(X_val_final)
        y_test_pred = model.predict(X_test_final)

        y_train_true, y_val_true, y_test_true = y_train_final, y_val_final, y_test_final
        history = None

    # === LSTM + XGBoost hybrid ===
    elif is_lstm_xgb_hybrid:
        seq_length = 24

        def create_sequences(X, seq_length):
            seqs = []
            for i in range(len(X)):
                if i < seq_length:
                    seq = np.repeat(X[0:1], seq_length, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-seq_length+1:i+1]
                seqs.append(seq)
            return np.array(seqs)

        X_train_3d = create_sequences(X_train_scaled, seq_length)
        X_val_3d = create_sequences(X_val_scaled, seq_length)
        X_test_3d = create_sequences(X_test_scaled, seq_length)

        X_train_2d, X_val_2d, X_test_2d = X_train_scaled, X_val_scaled, X_test_scaled

        model = LSTMXGBoostHybrid(X_train_3d.shape[1:])
        model.fit(X_train_3d, X_train_2d, y_train_split, X_val_3d, X_val_2d, y_val_split)

        y_train_pred = model.predict(X_train_3d, X_train_2d)
        y_val_pred = model.predict(X_val_3d, X_val_2d)
        y_test_pred = model.predict(X_test_3d, X_test_2d)

        y_train_true, y_val_true, y_test_true = y_train_split, y_val_split, y_test_raw
        history = None

    # === Deep learning models ===
    else:
        seq_length = 24

        def create_sequences(X, seq_length):
            seqs = []
            for i in range(len(X)):
                if i < seq_length:
                    seq = np.repeat(X[0:1], seq_length, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-seq_length+1:i+1]
                seqs.append(seq)
            return np.array(seqs)

        X_train_final = create_sequences(X_train_scaled, seq_length)
        X_val_final = create_sequences(X_val_scaled, seq_length)
        X_test_final = create_sequences(X_test_scaled, seq_length)

        if model_type == "lstm":
            model = build_lstm_model(X_train_final.shape[1:])
        elif model_type == "transformer":
            model = build_transformer_model(X_train_final.shape[1:])
        elif model_type == "cnn":
            model = build_cnn_model(X_train_final.shape[1:])
        elif model_type == "cnn_lstm":
            model = build_cnn_lstm_hybrid_model(X_train_final.shape[1:])
        elif model_type == "lstm_transformer":
            model = build_hybrid_lstm_transformer_model(X_train_final.shape[1:])

        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, min_delta=1e-5, monitor="val_loss"),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=7, min_lr=1e-6)
        ]

        history = model.fit(
            X_train_final, y_train_scaled,
            validation_data=(X_val_final, y_val_scaled),
            epochs=200,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=0
        )

        y_train_pred = scaler_y.inverse_transform(model.predict(X_train_final))
        y_val_pred = scaler_y.inverse_transform(model.predict(X_val_final))
        y_test_pred = scaler_y.inverse_transform(model.predict(X_test_final))

        y_train_true = scaler_y.inverse_transform(y_train_scaled)
        y_val_true = scaler_y.inverse_transform(y_val_scaled)
        y_test_true = scaler_y.inverse_transform(y_test_scaled)

    # === Metrics ===
    def calc(y_true, y_pred):
        return (
            r2_score(y_true, y_pred),
            np.sqrt(mean_squared_error(y_true, y_pred)),
            mean_absolute_error(y_true, y_pred)
        )

    metrics = {
        'train': calc(y_train_true, y_train_pred),
        'val': calc(y_val_true, y_val_pred),
        'test': calc(y_test_true, y_test_pred)
    }

    # Store predictions for scatter plots
    predictions = {
        'y_test': y_test_true.flatten() if hasattr(y_test_true, 'flatten') else y_test_true,
        'y_pred': y_test_pred.flatten() if hasattr(y_test_pred, 'flatten') else y_test_pred,
        'y_raw': X_test_raw[:, 0]  # First feature is raw sensor reading
    }

    return model, history, metrics, predictions


# =======================================================================================
# MAIN: Test all sensors and models (no saving/loading)
# =======================================================================================
def get_model_save_path(sensor: str, model_type: str) -> Path:
    """Get the save path for a specific model"""
    models_dir = Path("./saved_models")
    sensor_dir = models_dir / sensor.lower()
    sensor_dir.mkdir(parents=True, exist_ok=True)
    return sensor_dir / f"{model_type}.pkl"

def get_results_save_path() -> Path:
    """Get the save path for all results"""
    results_dir = Path("./saved_results")
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return results_dir / f"all_results_{timestamp}.pkl"

def get_latest_results_path() -> Path:
    """Get the path to the latest results file"""
    results_dir = Path("./saved_results")
    if not results_dir.exists():
        return None

    result_files = list(results_dir.glob("all_results_*.pkl"))
    if not result_files:
        return None

    # Return the most recent file
    return max(result_files, key=lambda x: x.stat().st_mtime)

def model_exists(sensor: str, model_type: str) -> bool:
    """Check if a trained model exists for the given sensor and model type"""
    model_path = get_model_save_path(sensor, model_type)
    return model_path.exists()

def save_model_and_results(model, history, metrics, sensor: str, model_type: str):
    """Save a trained model and its results"""
    model_path = get_model_save_path(sensor, model_type)

    # Prepare data to save
    save_data = {
        'metrics': metrics,
        'history': history,
        'model_type': model_type,
        'sensor': sensor,
        'timestamp': datetime.now().isoformat()
    }

    # Handle different model types
    if model_type in ["lstm", "transformer", "cnn", "cnn_lstm", "lstm_transformer"]:
        # Deep learning models - save as Keras models
        model_file = model_path.with_suffix('.h5')
        model.save(model_file, save_format='h5')
        save_data['model_file'] = str(model_file)
        save_data['model_saved_separately'] = True

    elif model_type == "lstm_xgb":
        # Hybrid model - save components separately
        lstm_file = model_path.with_name(model_path.stem + '_lstm.h5')
        xgb_file = model_path.with_name(model_path.stem + '_xgb.pkl')
        meta_file = model_path.with_name(model_path.stem + '_meta.pkl')

        # Save LSTM component
        model.lstm_model.save(lstm_file, save_format='h5')

        # Save XGBoost component
        with open(xgb_file, 'wb') as f:
            pickle.dump(model.xgboost_model, f)

        # Save meta model
        with open(meta_file, 'wb') as f:
            pickle.dump(model.meta_model, f)

        save_data['lstm_file'] = str(lstm_file)
        save_data['xgb_file'] = str(xgb_file)
        save_data['meta_file'] = str(meta_file)
        save_data['input_shape'] = model.input_shape
        save_data['model_saved_separately'] = True

    else:
        # Traditional ML models - save with pickle
        save_data['model'] = model
        save_data['model_saved_separately'] = False

    # Save the metadata and model (if applicable)
    with open(model_path, 'wb') as f:
        pickle.dump(save_data, f)

    print(f"💾 Saved {model_type.upper()} model for {sensor} to {model_path}")

def load_model_and_results(sensor: str, model_type: str):
    """Load a trained model and its results"""
    model_path = get_model_save_path(sensor, model_type)

    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return None, None, None

    try:
        # Load metadata
        with open(model_path, 'rb') as f:
            save_data = pickle.load(f)

        metrics = save_data['metrics']
        history = save_data.get('history')

        # Load model based on type
        if save_data.get('model_saved_separately', False):
            if model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm"]:
                # Load deep learning model
                model_file = save_data['model_file']
                if os.path.exists(model_file):
                    model = keras.models.load_model(model_file)
                else:
                    print(f"❌ Model file not found: {model_file}")
                    return None, None, None

            elif model_type == "lstm_xgb":
                # Load hybrid model components
                lstm_file = save_data['lstm_file']
                xgb_file = save_data['xgb_file']
                meta_file = save_data['meta_file']
                input_shape = save_data['input_shape']

                if all(os.path.exists(f) for f in [lstm_file, xgb_file, meta_file]):
                    # Reconstruct hybrid model
                    model = LSTMXGBoostHybrid(input_shape)
                    model.lstm_model = keras.models.load_model(lstm_file)

                    with open(xgb_file, 'rb') as f:
                        model.xgboost_model = pickle.load(f)

                    with open(meta_file, 'rb') as f:
                        model.meta_model = pickle.load(f)
                else:
                    print(f"❌ One or more hybrid model files not found")
                    return None, None, None
        else:
            # Traditional ML model
            model = save_data['model']

        print(f"✅ Loaded {model_type.upper()} model for {sensor}")
        return model, history, metrics

    except Exception as e:
        print(f"❌ Error loading model {model_type} for {sensor}: {e}")
        return None, None, None

def save_all_results(all_results: dict, all_histories: dict) -> Path:
    """Save all results and histories to a file"""
    results_path = get_results_save_path()

    save_data = {
        'all_results': all_results,
        'all_histories': all_histories,
        'timestamp': datetime.now().isoformat(),
        'sensors': list(all_results.keys()),
        'model_types': list(next(iter(all_results.values())).keys()) if all_results else []
    }

    with open(results_path, 'wb') as f:
        pickle.dump(save_data, f)

    print(f"💾 Saved all results to {results_path}")
    return results_path

def load_latest_results():
    """Load the latest saved results"""
    results_path = get_latest_results_path()

    if results_path is None:
        print("❌ No saved results found")
        return None, None

    try:
        with open(results_path, 'rb') as f:
            save_data = pickle.load(f)

        all_results = save_data['all_results']
        all_histories = save_data['all_histories']

        print(f"✅ Loaded results from {results_path}")
        print(f"   Timestamp: {save_data['timestamp']}")
        print(f"   Sensors: {save_data['sensors']}")
        print(f"   Model types: {save_data['model_types']}")

        return all_results, all_histories

    except Exception as e:
        print(f"❌ Error loading results from {results_path}: {e}")
        return None, None

def clean_incompatible_models():
    """Clean up any incompatible saved models"""
    models_dir = Path("./saved_models")
    if not models_dir.exists():
        return

    print("🧹 Cleaning up potentially incompatible models...")

    # Remove old model files that might have compatibility issues
    old_files = list(models_dir.glob("*.pkl")) + list(models_dir.glob("*.h5"))

    cleaned_count = 0
    for file_path in old_files:
        try:
            # Try to load the file to check compatibility
            if file_path.suffix == '.pkl':
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                # If we can load it, it's probably fine
            else:
                # For .h5 files, try to load with Keras
                keras.models.load_model(file_path)
        except Exception:
            # If loading fails, remove the file
            try:
                file_path.unlink()
                cleaned_count += 1
                print(f"🗑️ Removed incompatible model: {file_path.name}")
            except Exception as e:
                print(f"⚠️ Could not remove {file_path.name}: {e}")

    if cleaned_count > 0:
        print(f"✅ Cleaned up {cleaned_count} incompatible model files")
    else:
        print("✅ No incompatible models found")


if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')

    # Test all models (deep learning + traditional ML) with regime split for all 3 sensors
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
    model_types = ["rf", "svm", "mlr", "xgboost","lstm", "transformer", "lstm_transformer" ] #   "lstm", "transformer", "cnn", "cnn_lstm", "rf", "svm", "mlr", "xgboost", "lstm_xgb"
    

    # Configuration flags
    FORCE_RETRAIN = False  # Set to True to force retraining all models
    RETRAIN_DEEP_MODELS_ONLY = False  # Set to True to retrain only deep learning models

    # Check if we should load existing results or train new models
    print("🔍 Checking for existing saved models and results...")

    # Clean up any incompatible models first
    clean_incompatible_models()

    if FORCE_RETRAIN:
        print("🔄 FORCE_RETRAIN=True: Retraining all models...")
        use_saved_models = False
    elif RETRAIN_DEEP_MODELS_ONLY:
        print("🔄 RETRAIN_DEEP_MODELS_ONLY=True: Retraining deep learning models...")
        use_saved_models = False
    else:
        use_saved_models = True

    # Check if all models exist
    missing_models = []
    for sensor in sensors:
        for model_type in model_types:
            if not model_exists(sensor, model_type):
                missing_models.append(f"{sensor}_{model_type}")

    if missing_models:
        print(f"❌ Missing models: {missing_models[:5]}{'...' if len(missing_models) > 5 else ''}")
        print(f"📊 Total missing: {len(missing_models)} models")
        print("🔄 Will train missing models individually...")
        use_saved_models = False  # Force per-model loading/training
    else:
        print("✅ All models found! Loading saved models...")

    if use_saved_models:
        # Load existing results
        all_results, all_histories = load_latest_results()

        if all_results is None:
            print("⚠️ Could not load results. Training new models...")
            use_saved_models = False

    if not use_saved_models:
        print("🚀 Training new models...")
        all_results = {}
        all_histories = {}  # Store training histories for deep learning models
        all_predictions = {}  # Store predictions for scatter plots

        for sensor in sensors:
            print(f"\n{'='*100}")
            print(f"TESTING SENSOR: {sensor}")
            print(f"{'='*100}")

            sensor_results = {}
            sensor_histories = {}
            sensor_predictions = {}

            for model_type in model_types:
                print(f"\n--- Checking {model_type.upper()} Model for {sensor} ---")

                # Check if we should skip loading this model
                should_retrain = (FORCE_RETRAIN or
                                (RETRAIN_DEEP_MODELS_ONLY and model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", "lstm_xgb"]))

                # Check if this specific model exists and we're not forcing retrain
                if not should_retrain and model_exists(sensor, model_type):
                    print(f"📂 Loading existing {model_type.upper()} model...")
                    model, history, metrics = load_model_and_results(sensor, model_type)

                    if model is not None:
                        sensor_results[model_type] = metrics

                        # Store history for deep learning models
                        if history is not None and model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm"]:
                            sensor_histories[f"{sensor}_{model_type}"] = history

                        print(f"✅ {model_type.upper()} LOADED - Test Performance: R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")
                        continue

                # Train new model if not found or failed to load
                print(f"🔄 Training new {model_type.upper()} Model for {sensor}...")
                model, history, metrics, predictions = run_calibration_pipeline(data_path, sensor, model_type=model_type)
                sensor_results[model_type] = metrics
                sensor_predictions[model_type] = predictions

                # Save the trained model
                save_model_and_results(model, history, metrics, sensor, model_type)

                # Store history for deep learning models
                if history is not None and model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", "lstm_xgb"]:
                    sensor_histories[f"{sensor}_{model_type}"] = history

                print(f"✅ {model_type.upper()} Training Performance:   R²={metrics['train'][0]:.4f}, RMSE={metrics['train'][1]:.4f}, MAE={metrics['train'][2]:.4f}")
                print(f"✅ {model_type.upper()} Validation Performance: R²={metrics['val'][0]:.4f}, RMSE={metrics['val'][1]:.4f}, MAE={metrics['val'][2]:.4f}")
                print(f"✅ {model_type.upper()} Test Performance:       R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")

            all_results[sensor] = sensor_results
            all_predictions[sensor] = sensor_predictions
            all_histories.update(sensor_histories)

        # Save complete results
        print(f"\n{'='*100}")
        print("SAVING COMPLETE RESULTS")
        print(f"{'='*100}")
        results_file = save_all_results(all_results, all_histories)
        print(f"💾 All results saved to: {results_file}")

        # Generate scatter plots
        if 'lstm_transformer' in model_types and all_predictions:
            generate_scatter_plots(all_results, all_predictions)
    else:
        print(f"📂 Using saved results with {len(all_results)} sensors and {len(list(next(iter(all_results.values())).keys()))} models per sensor")

    print("\n" + "="*120)
    print("FINAL SUMMARY - ALL SENSORS AND MODELS")
    print("="*120)
    print(f"{'Sensor':<15} {'Model':<12} {'Set':<10} {'R²':<8} {'RMSE':<8} {'MAE':<8}")
    print("-"*120)

    for sensor, sensor_results in all_results.items():
        for model_name, metrics in sensor_results.items():
            for set_name, (r2, rmse, mae) in metrics.items():
                print(f"{sensor:<15} {model_name.upper():<12} {set_name.capitalize():<10} {r2:<8.4f} {rmse:<8.4f} {mae:<8.4f}")
            print("-"*60)
        print("="*60)

    # Find best model for each sensor by test R²
    print(f"\nBEST MODELS BY SENSOR (Test R²):")
    print("-"*50)
    for sensor, sensor_results in all_results.items():
        best_model = max(sensor_results.items(), key=lambda x: x[1]['test'][0])
        print(f"{sensor}: {best_model[0].upper()} (R² = {best_model[1]['test'][0]:.4f})")

    # Find overall best model across all sensors
    best_overall = None
    best_r2 = -float('inf')
    for sensor, sensor_results in all_results.items():
        for model_name, metrics in sensor_results.items():
            test_r2 = metrics['test'][0]
            if test_r2 > best_r2:
                best_r2 = test_r2
                best_overall = (sensor, model_name)

    print(f"\nOVERALL BEST MODEL: {best_overall[1].upper()} on {best_overall[0]} (R² = {best_r2:.4f})")

    # Generate comprehensive plots
    print(f"\n{'='*120}")
    print("GENERATING COMPREHENSIVE CALIBRATION ANALYSIS PLOTS")
    print(f"{'='*120}")

    # All plotting functionality has been removed - no charts will be generated
    print("📊 Chart generation skipped - all plotting functionality has been removed")
    print("💡 The model results are still calculated and saved, only visualization is disabled")

