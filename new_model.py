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
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

SEED = 42

# Set seeds for reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.experimental.enable_op_determinism()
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
SEQ_LENGTH = 24  # For sequence models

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
        layers.LSTM(64, input_shape=input_shape),
        layers.Dropout(0.3),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model

def build_transformer_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(model_dim)(inputs)
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim, dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    x = x[:, -1, :]
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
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
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model

# def build_cnn_lstm_hybrid_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 1, dropout: float = 0.1) -> keras.Model:
#     sequence_length, num_features = input_shape
#     inputs = keras.Input(shape=input_shape)
#     t = layers.Dense(model_dim)(inputs)
#     positions = tf.range(start=0, limit=sequence_length, delta=1)
#     position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
#     t = t + position_embedding
#     for _ in range(num_layers):
#         attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(t, t)
#         t = layers.LayerNormalization(epsilon=1e-6)(t + attn_out)
#         ffn = layers.Dense(model_dim * 4, activation="relu")(t)
#         ffn = layers.Dropout(dropout)(ffn)
#         ffn = layers.Dense(model_dim)(ffn)
#         t = layers.LayerNormalization(epsilon=1e-6)(t + ffn)
#     t = layers.GlobalAveragePooling1D()(t)
#     l = layers.LSTM(64, return_sequences=True)(inputs)
#     l = layers.LSTM(32)(l)
#     combined = layers.concatenate([t, l])
#     x = layers.Dense(32, activation="relu")(combined)
#     x = layers.Dropout(dropout)(x)
#     outputs = layers.Dense(1)(x)
#     model = keras.Model(inputs, outputs)
#     model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
#     return model

def build_hybrid_lstm_transformer_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 2, lstm_units: int = 64, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    x = x + position_embedding
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(1, model_dim // num_heads), dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    transformer_out = x[:, -1, :]
    lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)
    combined = layers.Concatenate()([transformer_out, lstm_out])
    combined = layers.Dropout(dropout)(combined)
    combined = layers.Dense(model_dim, activation="relu")(combined)
    outputs = layers.Dense(1)(combined)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse")
    return model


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
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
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

# ============================================================================
# TRADITIONAL ML MODELS
# ============================================================================
def build_random_forest_model():
    return RandomForestRegressor(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=1)

def build_svm_model():
    return SVR(kernel='rbf', C=1.0, gamma='scale')

def build_mlr_model():
    return MLR()

def build_xgboost_model():
    return xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED, n_jobs=1)

def run_calibration_pipeline(
    data_path: Path,
    sensor: str,
    model_type: Literal[
        "lstm", "transformer", "lstm_transformer",
        "cnn", "cnn_lstm", "rf", "svm", "mlr", "xgboost", "lstm_xgb"
    ] = "lstm_transformer",
    return_predictions: bool = False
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
        def create_sequences(X, SEQ_LENGTH):
            seqs = []
            for i in range(len(X)):
                if i < SEQ_LENGTH:
                    seq = np.repeat(X[0:1], SEQ_LENGTH, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-SEQ_LENGTH+1:i+1]
                seqs.append(seq)
            return np.array(seqs)

        X_train_3d = create_sequences(X_train_scaled, SEQ_LENGTH)
        X_val_3d = create_sequences(X_val_scaled, SEQ_LENGTH)
        X_test_3d = create_sequences(X_test_scaled, SEQ_LENGTH)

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

        def create_sequences(X, SEQ_LENGTH):
            seqs = []
            for i in range(len(X)):
                if i < SEQ_LENGTH:
                    seq = np.repeat(X[0:1], SEQ_LENGTH, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-SEQ_LENGTH+1:i+1]
                seqs.append(seq)
            return np.array(seqs)

        X_train_final = create_sequences(X_train_scaled, SEQ_LENGTH)
        X_val_final = create_sequences(X_val_scaled, SEQ_LENGTH)
        X_test_final = create_sequences(X_test_scaled, SEQ_LENGTH)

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

    if return_predictions:
        predictions = {
            "train": {"y_true": y_train_true.flatten(), "y_pred": y_train_pred.flatten()},
            "val": {"y_true": y_val_true.flatten(), "y_pred": y_val_pred.flatten()},
            "test": {"y_true": y_test_true.flatten(), "y_pred": y_test_pred.flatten()}
        }
        return model, history, metrics, predictions

    return model, history, metrics


# =======================================================================================
# PLOTTING FUNCTIONS
# =======================================================================================
def plot_single_learning_curve(history, sensor: str, model_type: str, test_metrics: tuple,
                                output_dir: str = "images/learning_curves"):
    """
    Plot and save learning curve for a single model immediately after training.

    Args:
        history: Training history from model.fit()
        sensor: Sensor name
        model_type: Model type
        test_metrics: (r2, rmse, mae) tuple for test set
        output_dir: Directory to save plots
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    epochs = range(1, len(history.history['loss']) + 1)
    train_loss = history.history['loss']
    val_loss = history.history['val_loss']

    # Plot with log scale
    ax.plot(epochs, train_loss, '-', linewidth=1.5, label='Training', color='#2E86AB')
    ax.plot(epochs, val_loss, '--', linewidth=1.5, label='Validation', color='#A23B72')

    # Mark early stopping point
    best_epoch = np.argmin(val_loss) + 1
    ax.axvline(x=best_epoch, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.plot(best_epoch, val_loss[best_epoch-1], 'r*', markersize=10)

    ax.set_yscale('log')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('MSE Loss (log scale)', fontsize=11)
    ax.set_title(f'{sensor} - {model_type.upper().replace("_", "-")}\nTest R²={test_metrics[0]:.4f}, RMSE={test_metrics[1]:.2f}',
                fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

    # Add convergence info
    ax.text(0.98, 0.05, f'Best: Epoch {best_epoch}',
           transform=ax.transAxes, fontsize=9,
           va='bottom', ha='right', style='italic',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    output_path = f"{output_dir}/{sensor}_{model_type}_learning_curve.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved learning curve to {output_path}")
    plt.close()


def plot_single_temporal_analysis(predictions: dict, sensor: str, model_type: str, test_metrics: tuple,
                                  start_idx: int = 1000, window_hours: int = 168,
                                  output_dir: str = "images/temporal_analysis"):
    """
    Plot temporal analysis for a single model immediately after training.

    Args:
        predictions: Dictionary with 'test' containing 'y_true' and 'y_pred'
        sensor: Sensor name
        model_type: Model type
        test_metrics: (r2, rmse, mae) tuple for test set
        start_idx: Starting index in test set
        window_hours: Length of window to display
        output_dir: Directory to save plots
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12

    y_true = predictions['test']['y_true']
    y_pred = predictions['test']['y_pred']

    # Create time index
    hours = np.arange(len(y_true))

    # Extract window
    end_idx = min(start_idx + window_hours, len(y_true))
    window_slice = slice(start_idx, end_idx)
    hours_window = hours[window_slice] - hours[start_idx]
    y_true_window = y_true[window_slice]
    y_pred_window = y_pred[window_slice]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Panel A: Time series overlay
    ax = axes[0]
    ax.plot(hours_window, y_true_window, 'k-', linewidth=2, label='Reference', zorder=10)
    ax.plot(hours_window, y_pred_window, '-', linewidth=1.5, alpha=0.8,
           label=f'{model_type.upper().replace("_", "-")} (R²={test_metrics[0]:.3f})', color='#2E86AB')

    ax.set_ylabel('PM2.5 (μg/m³)', fontsize=11)
    ax.set_xlabel('Hour', fontsize=11)
    ax.set_title(f'{sensor} - {model_type.upper().replace("_", "-")} Temporal Analysis',
                fontsize=12, fontweight='bold')
    ax.legend(loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3)

    # Panel B: Absolute error
    ax = axes[1]
    abs_error = np.abs(y_true_window - y_pred_window)
    ax.plot(hours_window, abs_error, '-', linewidth=1.5, alpha=0.8, color='#F77F00')

    mean_error = np.mean(abs_error)
    ax.axhline(y=mean_error, color='red', linestyle=':', linewidth=1,
              label=f'Mean Error: {mean_error:.2f} μg/m³')

    ax.set_ylabel('Absolute Error (μg/m³)', fontsize=11)
    ax.set_xlabel('Hour', fontsize=11)
    ax.legend(loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = f"{output_dir}/{sensor}_{model_type}_temporal_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved temporal analysis to {output_path}")
    plt.close()


# =======================================================================================
# MAIN: Test all sensors and models (no saving/loading)
# =======================================================================================
def plot_learning_curves(data_path: Path, sensors: List[str], models: List[str], output_path: str = "figure_4_11_learning_curves.png"):
    """
    Generate Figure 4.11: Learning curves for LSTM, Transformer, and CNN-LSTM
    
    Args:
        data_path: Path to data file
        sensors: List of sensor names
        models: List of model names (should be ['lstm', 'transformer', 'cnn_lstm'])
        output_path: Where to save the figure
    """
    # Smaller font sizes
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 7
    
    n_sensors = len(sensors)
    n_models = len(models)

    fig, axes = plt.subplots(n_models, n_sensors, figsize=(12, 10))

    # Handle different subplot array dimensions
    if n_models == 1 and n_sensors == 1:
        axes = np.array([[axes]])
    elif n_models == 1:
        axes = axes.reshape(1, -1)
    elif n_sensors == 1:
        axes = axes.reshape(-1, 1)

    panel_labels = [['(a)', '(b)', '(c)'],
                   ['(d)', '(e)', '(f)'],
                   ['(g)', '(h)', '(i)']]

    for row_idx, model_type in enumerate(models):
        for col_idx, sensor in enumerate(sensors):
            ax = axes[row_idx, col_idx]
            
            print(f"Training {model_type} for {sensor} to get learning curves...")

            # Run training to get history
            model, history, metrics = run_calibration_pipeline(
                data_path, sensor, model_type=model_type
            )
            
            if history is not None:
                epochs = range(1, len(history.history['loss']) + 1)
                train_loss = history.history['loss']
                val_loss = history.history['val_loss']
                
                # Plot with log scale for better visualization
                ax.plot(epochs, train_loss, '-', linewidth=1.5, label='Training', color='#2E86AB')
                ax.plot(epochs, val_loss, '--', linewidth=1.5, label='Validation', color='#A23B72')
                
                # Mark early stopping point
                best_epoch = np.argmin(val_loss) + 1
                ax.axvline(x=best_epoch, color='gray', linestyle=':', linewidth=1, alpha=0.7)
                ax.plot(best_epoch, val_loss[best_epoch-1], 'r*', markersize=8)
                
                ax.set_yscale('log')
                ax.set_xlabel('Epoch', fontsize=9)
                ax.set_ylabel('MSE Loss (log scale)', fontsize=9)
                ax.grid(True, alpha=0.3, linewidth=0.5)
                
                # Title removed per user request
                # if row_idx == 0:
                #     ax.set_title(f'{sensor}', fontsize=10, fontweight='bold')
                
                # Model name on left column
                if col_idx == 0:
                    ax.text(-0.25, 0.5, model_type.upper().replace('_', '-'), 
                           transform=ax.transAxes, fontsize=10, fontweight='bold',
                           rotation=90, va='center', ha='center')
                
                # Panel label
                ax.text(0.02, 0.98, panel_labels[row_idx][col_idx], 
                       transform=ax.transAxes, fontsize=11, fontweight='bold',
                       va='top', ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                
                # Legend only on first subplot
                if row_idx == 0 and col_idx == 0:
                    ax.legend(loc='upper right', framealpha=0.9, fontsize=7)
                
                # Add convergence info
                ax.text(0.98, 0.05, f'Best: Epoch {best_epoch}', 
                       transform=ax.transAxes, fontsize=7,
                       va='bottom', ha='right', style='italic',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7))
            else:
                ax.text(0.5, 0.5, 'No history available\n(Traditional ML model)', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=8)
                ax.set_xlabel('Epoch', fontsize=9)
                ax.set_ylabel('Loss', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved learning curves to {output_path}")
    plt.close()
    
    # Reset font sizes
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12


def plot_temporal_analysis(data_path: Path, sensor: str, models: List[str], 
                          start_idx: int = 1000, window_hours: int = 168,
                          zoom_start: int = 72, zoom_hours: int = 24,
                          output_path: str = "figure_4_12_temporal_analysis.png"):
    """
    Generate Figure 4.12: Temporal sequence analysis with three panels
    
    Args:
        data_path: Path to data file
        sensor: Sensor to analyze
        models: List of model names (should be ['lstm', 'transformer', 'cnn_lstm'])
        start_idx: Starting index in test set
        window_hours: Length of window to display (default 168 = 7 days)
        zoom_start: Hour offset for zoom panel
        zoom_hours: Hours to show in zoom (default 24)
        output_path: Where to save the figure
    """
    # Smaller font sizes
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 8
    
    # Collect predictions from all models
    predictions_data = {}
    
    print(f"\nGenerating predictions for temporal analysis ({sensor})...")
    for model_type in models:
        print(f"  Running {model_type}...")
        result = run_calibration_pipeline(data_path, sensor, model_type=model_type, 
                                         return_predictions=True)
        _, _, metrics, predictions = result
        predictions_data[model_type] = {
            'y_true': predictions['test']['y_true'],
            'y_pred': predictions['test']['y_pred'],
            'metrics': metrics['test']
        }
    
    # Use first model's true values (they're all the same)
    y_true = predictions_data[models[0]]['y_true']
    
    # Create time index (assuming hourly data)
    hours = np.arange(len(y_true))
    
    # Extract window for plotting
    end_idx = min(start_idx + window_hours, len(y_true))
    window_slice = slice(start_idx, end_idx)
    hours_window = hours[window_slice] - hours[start_idx]
    y_true_window = y_true[window_slice]
    
    # Model colors
    colors = {'lstm': '#2E86AB', 'transformer': '#F77F00', 'cnn_lstm': '#06A77D'}
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Panel A: Time series overlay
    ax = axes[0]
    ax.plot(hours_window, y_true_window, 'k-', linewidth=2, label='Reference', zorder=10)
    
    for model_type in models:
        y_pred = predictions_data[model_type]['y_pred'][window_slice]
        r2, rmse, mae = predictions_data[model_type]['metrics']
        label = f'{model_type.upper().replace("_", "-")} (R²={r2:.3f}, RMSE={rmse:.2f})'
        ax.plot(hours_window, y_pred, '-', linewidth=1.5, alpha=0.8, 
               label=label, color=colors[model_type])
    
    ax.set_ylabel('PM2.5 (μg/m³)', fontsize=9)
    ax.set_xlabel('Hour', fontsize=9)
    ax.legend(loc='best', framealpha=0.95, fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    
    # Panel label
    ax.text(0.01, 0.98, '(a)', transform=ax.transAxes, fontsize=12, fontweight='bold',
           va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    # Highlight pollution episode if exists
    high_pollution = y_true_window > 40
    if np.any(high_pollution):
        ax.axhspan(40, y_true_window.max(), alpha=0.1, color='red', zorder=0)
        ax.text(0.99, 0.98, 'Pollution Episode\n(PM2.5 > 40 μg/m³)', 
               transform=ax.transAxes, fontsize=7, va='top', ha='right',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='mistyrose', alpha=0.8))
    
    # Panel B: Absolute error time series
    ax = axes[1]
    
    for model_type in models:
        y_pred = predictions_data[model_type]['y_pred'][window_slice]
        abs_error = np.abs(y_true_window - y_pred)
        ax.plot(hours_window, abs_error, '-', linewidth=1.5, alpha=0.8,
               label=model_type.upper().replace("_", "-"), color=colors[model_type])
    
    ax.set_ylabel('Absolute Error (μg/m³)', fontsize=9)
    ax.set_xlabel('Hour', fontsize=9)
    ax.legend(loc='best', framealpha=0.95, fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    
    # Panel label
    ax.text(0.01, 0.98, '(b)', transform=ax.transAxes, fontsize=12, fontweight='bold',
           va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    # Add mean error lines
    for model_type in models:
        y_pred = predictions_data[model_type]['y_pred'][window_slice]
        mean_error = np.mean(np.abs(y_true_window - y_pred))
        ax.axhline(y=mean_error, color=colors[model_type], linestyle=':', 
                  linewidth=1, alpha=0.5)
    
    # Panel C: Zoomed view
    ax = axes[2]
    zoom_slice = slice(start_idx + zoom_start, start_idx + zoom_start + zoom_hours)
    hours_zoom = hours[zoom_slice] - hours[start_idx + zoom_start]
    y_true_zoom = y_true[zoom_slice]
    
    ax.plot(hours_zoom, y_true_zoom, 'ko-', linewidth=2.5, markersize=4, 
           label='Reference', zorder=10)
    
    for model_type in models:
        y_pred = predictions_data[model_type]['y_pred'][zoom_slice]
        ax.plot(hours_zoom, y_pred, 'o-', linewidth=1.5, markersize=3, alpha=0.8,
               label=model_type.upper().replace("_", "-"), color=colors[model_type])
    
    ax.set_ylabel('PM2.5 (μg/m³)', fontsize=9)
    ax.set_xlabel('Hour (Relative to Zoom Start)', fontsize=9)
    ax.legend(loc='best', framealpha=0.95, fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    
    # Panel label
    ax.text(0.01, 0.98, '(c)', transform=ax.transAxes, fontsize=12, fontweight='bold',
           va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    # Highlight rapid changes
    if len(y_true_zoom) > 1:
        rate_of_change = np.abs(np.diff(y_true_zoom))
        max_change_idx = np.argmax(rate_of_change)
        if rate_of_change[max_change_idx] > 5:
            ax.axvspan(max_change_idx, max_change_idx+1, alpha=0.15, 
                      color='orange', zorder=0)
            ax.text(0.99, 0.02, f'Max change:\n{rate_of_change[max_change_idx]:.1f} μg/m³/hr', 
                   transform=ax.transAxes, fontsize=7, va='bottom', ha='right',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='moccasin', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved temporal analysis to {output_path}")
    plt.close()
    
    # Reset font sizes
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12

if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
    model_types = ["lstm_transformer"]  # You can add more models here
    #"rf", 'svm', 'mlr', 'xgboost', 'transformer', 'lstm', 'lstm_transformer'
    print("🚀 Training and evaluating models (no saving or loading)...")

    all_results = {}

    for sensor in sensors:
        print(f"\n{'='*100}\nTESTING SENSOR: {sensor}\n{'='*100}")
        sensor_results = {}

        for model_type in model_types:
            print(f"\n--- Training {model_type.upper()} Model for {sensor} ---")
            model, history, metrics = run_calibration_pipeline(data_path, sensor, model_type=model_type)

            print(f"✅ TRAIN: R²={metrics['train'][0]:.4f}, RMSE={metrics['train'][1]:.4f}, MAE={metrics['train'][2]:.4f}")
            print(f"✅ VAL:   R²={metrics['val'][0]:.4f}, RMSE={metrics['val'][1]:.4f}, MAE={metrics['val'][2]:.4f}")
            print(f"✅ TEST:  R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")

            # Generate plots immediately after training if it's a deep learning model
            if model_type in ['lstm', 'transformer', 'cnn_lstm', 'lstm_transformer'] and history is not None:
                print(f"\n📊 Generating learning curve for {model_type}...")
                plot_single_learning_curve(history, sensor, model_type, metrics['test'])

                # Generate temporal analysis for this model
                print(f"📊 Generating temporal analysis for {model_type}...")
                result = run_calibration_pipeline(data_path, sensor, model_type=model_type, return_predictions=True)
                _, _, _, predictions = result
                plot_single_temporal_analysis(predictions, sensor, model_type, metrics['test'])

            sensor_results[model_type] = metrics

        all_results[sensor] = sensor_results

    # === Print Summary ===
    print("\n" + "="*120)
    print("FINAL SUMMARY - ALL SENSORS AND MODELS")
    print("="*120)
    print(f"{'Sensor':<15} {'Model':<15} {'Set':<10} {'R²':<8} {'RMSE':<8} {'MAE':<8}")
    print("-"*120)

    for sensor, sensor_results in all_results.items():
        for model_name, metrics in sensor_results.items():
            for set_name, (r2, rmse, mae) in metrics.items():
                print(f"{sensor:<15} {model_name.upper():<15} {set_name.capitalize():<10} {r2:<8.4f} {rmse:<8.4f} {mae:<8.4f}")
        print("-"*60)

    # === Best Models ===
    print("\nBEST MODELS BY SENSOR (Test R²):")
    print("-"*50)
    for sensor, sensor_results in all_results.items():
        best_model = max(sensor_results.items(), key=lambda x: x[1]['test'][0])
        print(f"{sensor}: {best_model[0].upper()} (R² = {best_model[1]['test'][0]:.4f})")

    print("\n🎯 OVERALL BEST MODEL:")
    best_overall = None
    best_r2 = -float('inf')
    for sensor, results in all_results.items():
        for model_name, metrics in results.items():
            if metrics['test'][0] > best_r2:
                best_overall = (sensor, model_name)
                best_r2 = metrics['test'][0]
    print(f"{best_overall[1].upper()} on {best_overall[0]} (R² = {best_r2:.4f})")



