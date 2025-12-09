#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR
from tensorflow import keras
from tensorflow.keras import layers, Sequential

from scipy.stats import ttest_rel
import numpy as np

# Set Times New Roman font globally
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()

TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"
BATCH_SIZE = 32
SEQ_LENGTH = 24
SAVE_DIR = Path("./saved_models")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

def numpy_serializable(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError

class RegimeBasedCalibrator:
    def __init__(self, n_regimes: int = 3):
        self.n_regimes = n_regimes
        self.regime_models = {}
        self.regime_classifier = None
        self.regime_stats = {}

    def _get_regime_name(self, mean_pm25: float) -> str:
        if mean_pm25 < 15:
            return "Clean"
        if mean_pm25 < 35:
            return "Moderate"
        return "Polluted"

    def identify_regimes(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, Dict]:
        gmm = GaussianMixture(n_components=self.n_regimes, random_state=SEED)
        data_for_clustering = np.column_stack([X[:, 0], y])
        regime_labels = gmm.fit_predict(data_for_clustering)
        regime_stats = {}
        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            regime_stats[regime] = {
                "mean_pm25": float(np.nanmean(y[mask])) if mask.sum() > 0 else float("nan"),
                "std_pm25": float(np.nanstd(y[mask])) if mask.sum() > 0 else float("nan"),
                "count": int(mask.sum()),
                "label": self._get_regime_name(np.nanmean(y[mask])) if mask.sum() > 0 else "Unknown",
            }
        self.regime_stats = regime_stats
        return regime_labels, regime_stats

    def fit(self, X: np.ndarray, y: np.ndarray):
        regime_labels, _ = self.identify_regimes(X, y)
        clf = RandomForestClassifier(n_estimators=50, random_state=SEED)
        clf.fit(X, regime_labels)
        self.regime_classifier = clf
        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            if mask.sum() > 10:
                X_regime = X[mask]
                y_regime = y[mask]
                model = LinearRegression() if self.regime_stats[regime]["label"] == "Clean" else RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=SEED
                )
                model.fit(X_regime, y_regime)
                self.regime_models[regime] = model
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        regimes = self.regime_classifier.predict(X)
        preds = np.zeros(len(X))
        for regime, model in self.regime_models.items():
            mask = regimes == regime
            if mask.sum() > 0:
                preds[mask] = model.predict(X[mask])
        return preds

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
    return df

def create_features(df: pd.DataFrame, sensor: str) -> Tuple[pd.DataFrame, List[str]]:
    cols_to_keep = [sensor, TARGET_COL, "Temp", "RH", DATETIME_COL]
    for c in cols_to_keep:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' missing for create_features")
    dfc = df[cols_to_keep].copy()
    missing_before = int(dfc[sensor].isnull().sum())
    if sensor == "AVO_002_PM2.5":
        dfc = dfc.dropna(subset=[sensor]).reset_index(drop=True)
    else:
        dfc[sensor] = dfc[sensor].interpolate(method="linear").fillna(dfc[sensor].median())
    dfc = dfc.bfill().ffill()
    selected_features = [sensor, "RH", "Temp"]
    return dfc, selected_features

def build_lstm_model(input_shape: tuple) -> keras.Model:
    model = keras.Sequential([
        layers.LSTM(64, input_shape=input_shape),
        layers.Dropout(0.3),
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

def build_cnn_model(input_shape: tuple) -> keras.Model:
    model = Sequential([
        layers.Input(shape=input_shape),
        layers.Permute((2, 1)),
        layers.Conv1D(filters=64, kernel_size=2),
        layers.ReLU(),
        layers.Flatten(),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def build_cnn_lstm_hybrid_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 1, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    t = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    t = t + position_embedding
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(1, model_dim // num_heads), dropout=dropout)(t, t)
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
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model

def build_random_forest_model():
    return RandomForestRegressor(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=1)

def build_svm_model():
    return SVR(kernel="rbf", C=1.0, gamma="scale")

def build_mlr_model():
    return LinearRegression()

def build_xgboost_model():
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED, n_jobs=1)

def sequence_builder(X: np.ndarray, seq_length: int) -> np.ndarray:
    seqs = []
    for i in range(len(X)):
        if i < seq_length:
            seq = np.repeat(X[0:1], seq_length, axis=0)
            seq[-i-1:] = X[:i+1]
        else:
            seq = X[i-seq_length+1:i+1]
        seqs.append(seq)
    return np.array(seqs)

def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    return float(r2_score(y_true, y_pred)), float(np.sqrt(mean_squared_error(y_true, y_pred))), float(mean_absolute_error(y_true, y_pred))

def metrics_to_dict(metrics_tuple: Tuple[float, float, float]) -> Dict[str, float]:
    return {"r2": metrics_tuple[0], "rmse": metrics_tuple[1], "mae": metrics_tuple[2]}

def load_metrics_file(sensor_dir: Path) -> Dict:
    metrics_path = sensor_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as fh:
            return json.load(fh)
    return {}

def save_metrics_file(sensor_dir: Path, all_metrics: Dict):
    metrics_path = sensor_dir / "metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(all_metrics, fh, indent=2, default=numpy_serializable)

def model_exists(sensor: str, model_name: str) -> Tuple[bool, Optional[Path]]:
    sensor_dir = SAVE_DIR / sensor
    for ext in [".keras", ".h5", ".pkl"]:
        p = sensor_dir / f"{model_name}{ext}"
        if p.exists():
            return True, p
    return False, None

def save_model(model, sensor: str, model_name: str, metrics: Dict, is_deep: bool, artifacts: Optional[Dict] = None):
    sensor_dir = SAVE_DIR / sensor
    sensor_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().isoformat() + "Z"
    if is_deep:
        model_path = sensor_dir / f"{model_name}.keras"
        model.save(model_path)
    else:
        model_path = sensor_dir / f"{model_name}.pkl"
        joblib.dump(model, model_path)

    # Save artifacts if provided (history, predictions, scalers, etc.)
    if artifacts is not None:
        artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
        joblib.dump(artifacts, artifacts_path)
        print(f"Saved artifacts for {model_name} -> {artifacts_path}")

    all_metrics = load_metrics_file(sensor_dir)
    entry = {
        "last_saved": timestamp,
        "metrics": {
            "train": metrics_to_dict(metrics["train"]),
            "val": metrics_to_dict(metrics["val"]),
            "test": metrics_to_dict(metrics["test"])
        }
    }
    history = all_metrics.get(model_name, {}).get("history", [])
    history.append({"timestamp": timestamp, "metrics": entry["metrics"]})
    all_metrics[model_name] = {"last_saved": timestamp, "history": history}
    save_metrics_file(sensor_dir, all_metrics)
    print(f"Saved {model_name} for {sensor} -> {model_path}")

def load_model(sensor: str, model_name: str):
    sensor_dir = SAVE_DIR / sensor
    for ext in [".keras", ".h5", ".pkl"]:
        path = sensor_dir / f"{model_name}{ext}"
        if path.exists():
            if ext in [".keras", ".h5"]:
                return keras.models.load_model(path)
            return joblib.load(path)
    raise FileNotFoundError(f"{model_name} not found for sensor {sensor}")

def load_model_artifacts(sensor: str, model_name: str) -> Optional[Dict]:
    """
    Load saved artifacts for a model (history, predictions, scalers, etc.)

    Returns None if artifacts don't exist
    """
    sensor_dir = SAVE_DIR / sensor
    artifacts_path = sensor_dir / f"{model_name}_artifacts.pkl"
    if artifacts_path.exists():
        return joblib.load(artifacts_path)
    return None

def delete_model(sensor: str, model_name: str):
    sensor_dir = SAVE_DIR / sensor
    removed = False
    for ext in [".keras", ".h5", ".pkl"]:
        path = sensor_dir / f"{model_name}{ext}"
        if path.exists():
            path.unlink()
            removed = True
    metrics_path = sensor_dir / "metrics.json"
    if metrics_path.exists():
        all_metrics = load_metrics_file(sensor_dir)
        if model_name in all_metrics:
            del all_metrics[model_name]
            save_metrics_file(sensor_dir, all_metrics)
    if removed:
        print(f"Deleted {model_name} for {sensor}")
    else:
        print(f"No saved model {model_name} for {sensor} to delete")

def run_calibration_pipeline(data_path: Path, sensor: str, model_type: Literal["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", "rf", "svm", "mlr", "xgboost", "lstm_xgb"] = "lstm_transformer", return_predictions: bool = False) -> Tuple[object, Optional[dict], Dict]:
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)
    X = dfc[features].values
    y = dfc[TARGET_COL].values
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, shuffle=False)
    temp_regime_model = RegimeBasedCalibrator(n_regimes=3)
    regime_labels, regime_stats = temp_regime_model.identify_regimes(X_train_raw, y_train_raw)
    train_indices, val_indices = [], []
    for regime in range(3):
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        if len(regime_indices) > 10:
            split_idx = int(len(regime_indices) * 0.8)
            train_indices.extend(list(regime_indices[:split_idx]))
            val_indices.extend(list(regime_indices[split_idx:]))
        else:
            train_indices.extend(list(regime_indices))
    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices) if len(val_indices) > 0 else np.array([], dtype=int)
    X_train_split = X_train_raw[train_indices]
    X_val_split = X_train_raw[val_indices] if val_indices.size > 0 else X_train_raw[train_indices]
    y_train_split = y_train_raw[train_indices]
    y_val_split = y_train_raw[val_indices] if val_indices.size > 0 else y_train_raw[train_indices]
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
    elif is_lstm_xgb_hybrid:
        X_train_3d = sequence_builder(X_train_scaled, SEQ_LENGTH)
        X_val_3d = sequence_builder(X_val_scaled, SEQ_LENGTH)
        X_test_3d = sequence_builder(X_test_scaled, SEQ_LENGTH)
        X_train_2d, X_val_2d, X_test_2d = X_train_scaled, X_val_scaled, X_test_scaled
        class LSTMXGBoostHybrid:
            def __init__(self, input_shape):
                self.input_shape = input_shape
                self.lstm = build_lstm_model(input_shape)
                self.xgb = build_xgboost_model()
            def fit(self, Xseq, X2d, y, Xseq_val, X2d_val, y_val):
                self.lstm.fit(Xseq, y.reshape(-1,1), epochs=5, batch_size=BATCH_SIZE, verbose=0)
                lstm_feats = self.lstm.predict(Xseq).reshape(-1,1)
                self.xgb.fit(np.hstack([X2d, lstm_feats]), y)
            def predict(self, Xseq, X2d):
                lstm_feats = self.lstm.predict(Xseq).reshape(-1,1)
                return self.xgb.predict(np.hstack([X2d, lstm_feats]))
        model = LSTMXGBoostHybrid(X_train_3d.shape[1:])
        model.fit(X_train_3d, X_train_2d, y_train_split, X_val_3d, X_val_2d, y_val_split)
        y_train_pred = model.predict(X_train_3d, X_train_2d)
        y_val_pred = model.predict(X_val_3d, X_val_2d)
        y_test_pred = model.predict(X_test_3d, X_test_2d)
        y_train_true, y_val_true, y_test_true = y_train_split, y_val_split, y_test_raw
        history = None
    else:
        X_train_final = sequence_builder(X_train_scaled, SEQ_LENGTH)
        X_val_final = sequence_builder(X_val_scaled, SEQ_LENGTH)
        X_test_final = sequence_builder(X_test_scaled, SEQ_LENGTH)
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
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=7, min_lr=1e-6)
        ]
        history = model.fit(X_train_final, y_train_scaled, validation_data=(X_val_final, y_val_scaled), epochs=200, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=0)
        y_train_pred = RobustScaler().fit(y_train_scaled).inverse_transform(model.predict(X_train_final)) if False else np.squeeze(model.predict(X_train_final))
        y_val_pred = np.squeeze(model.predict(X_val_final))
        y_test_pred = np.squeeze(model.predict(X_test_final))
        y_train_true = np.squeeze(scaler_y.inverse_transform(y_train_scaled))
        y_val_true = np.squeeze(scaler_y.inverse_transform(y_val_scaled))
        y_test_true = np.squeeze(scaler_y.inverse_transform(y_test_scaled))
        try:
            y_train_pred = np.squeeze(scaler_y.inverse_transform(y_train_pred.reshape(-1,1)))
            y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred.reshape(-1,1)))
            y_test_pred = np.squeeze(scaler_y.inverse_transform(y_test_pred.reshape(-1,1)))
        except Exception:
            pass
    metrics = {
        "train": calc_metrics(y_train_true, y_train_pred),
        "val": calc_metrics(y_val_true, y_val_pred),
        "test": calc_metrics(y_test_true, y_test_pred),
    }

    # Create artifacts for saving (used by plotting functions)
    artifacts = {
        "history": history.history if history is not None else None,
        "predictions": {
            "train": {"y_true": y_train_true, "y_pred": y_train_pred},
            "val": {"y_true": y_val_true, "y_pred": y_val_pred},
            "test": {"y_true": y_test_true, "y_pred": y_test_pred}
        },
        "scalers": {
            "scaler_X": scaler_X,
            "scaler_y": scaler_y
        },
        "test_sequences": X_test_final if not is_traditional_ml and not is_lstm_xgb_hybrid else None,
        "model_type": model_type,
        "is_deep": not is_traditional_ml and not is_lstm_xgb_hybrid
    }

    if return_predictions:
        predictions = {
            "train": {"y_true": y_train_true, "y_pred": y_train_pred},
            "val": {"y_true": y_val_true, "y_pred": y_val_pred},
            "test": {"y_true": y_test_true, "y_pred": y_test_pred}
        }
        return model, history, metrics, predictions, artifacts

    return model, history, metrics, artifacts

def load_all_saved_models() -> Dict[str, List[str]]:
    result = {}
    for sensor_dir in SAVE_DIR.iterdir():
        if not sensor_dir.is_dir():
            continue
        models = []
        for p in sensor_dir.iterdir():
            if p.suffix in [".keras", ".h5", ".pkl"]:
                models.append(p.stem)
        if models:
            result[sensor_dir.name] = sorted(set(models))
    return result

def analyze_model_performance_by_regime(data_path: Path, sensor: str, model_name: str) -> Dict:
    """
    Analyze a saved model's performance broken down by pollution regime.

    Args:
        data_path: Path to the data file
        sensor: Sensor name (e.g., "AVO_001_PM2.5")
        model_name: Model name (e.g., "xgboost", "lstm_transformer")

    Returns:
        Dictionary with regime-specific performance metrics
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    # Load the saved model
    try:
        model = load_model(sensor, model_name)
    except FileNotFoundError:
        raise ValueError(f"Model '{model_name}' not found for sensor '{sensor}'")

    # Load and prepare data (same as training pipeline)
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)
    X = dfc[features].values
    y = dfc[TARGET_COL].values

    # Split data (same as training)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Identify regimes in training data
    regime_calibrator = RegimeBasedCalibrator(n_regimes=3)
    regime_labels_train, regime_stats = regime_calibrator.identify_regimes(X_train_raw, y_train_raw)

    # Train regime classifier
    regime_calibrator.regime_classifier = RandomForestClassifier(n_estimators=50, random_state=SEED)
    regime_calibrator.regime_classifier.fit(X_train_raw, regime_labels_train)

    # Classify test observations into regimes
    test_regimes = regime_calibrator.regime_classifier.predict(X_test_raw)

    # Prepare test data for model prediction
    is_traditional_ml = model_name in ["rf", "svm", "mlr", "xgboost"]

    # Create regime-based train/val split for scaling
    train_indices, val_indices = [], []
    for regime in range(3):
        regime_mask = regime_labels_train == regime
        regime_indices = np.where(regime_mask)[0]
        if len(regime_indices) > 10:
            split_idx = int(len(regime_indices) * 0.8)
            train_indices.extend(list(regime_indices[:split_idx]))
            val_indices.extend(list(regime_indices[split_idx:]))
        else:
            train_indices.extend(list(regime_indices))

    train_indices = np.array(train_indices)
    X_train_split = X_train_raw[train_indices]
    y_train_split = y_train_raw[train_indices]

    # Fit scalers
    scaler_X = RobustScaler().fit(X_train_split)
    scaler_y = RobustScaler().fit(y_train_split.reshape(-1, 1))

    # Scale test data
    X_test_scaled = scaler_X.transform(X_test_raw)

    # Get predictions based on model type
    if is_traditional_ml:
        y_test_pred = model.predict(X_test_scaled)
    else:
        # Deep learning models need sequences
        X_test_seq = sequence_builder(X_test_scaled, SEQ_LENGTH)
        y_test_pred_scaled = model.predict(X_test_seq)
        y_test_pred = np.squeeze(scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1)))

    # Calculate overall metrics
    overall_metrics = calc_metrics(y_test_raw, y_test_pred)

    # Calculate regime-specific metrics
    regime_performance = {}
    for regime in range(3):
        regime_mask = test_regimes == regime
        count = regime_mask.sum()

        if count > 0:
            y_true_regime = y_test_raw[regime_mask]
            y_pred_regime = y_test_pred[regime_mask]

            r2, rmse, mae = calc_metrics(y_true_regime, y_pred_regime)

            regime_performance[regime] = {
                "regime_label": regime_calibrator._get_regime_name(y_true_regime.mean()),
                "count": int(count),
                "mean_pm25": float(y_true_regime.mean()),
                "std_pm25": float(y_true_regime.std()),
                "metrics": {
                    "r2": r2,
                    "rmse": rmse,
                    "mae": mae
                },
                "y_true": y_true_regime,
                "y_pred": y_pred_regime
            }

    results = {
        "sensor": sensor,
        "model": model_name,
        "overall_metrics": {
            "r2": overall_metrics[0],
            "rmse": overall_metrics[1],
            "mae": overall_metrics[2]
        },
        "total_test_samples": len(y_test_raw),
        "regime_performance": regime_performance,
        "regime_stats_train": regime_stats
    }

    return results


def print_regime_performance(results: Dict):
    """Pretty print regime-based performance analysis"""
    print(f"\n{'='*100}")
    print(f"REGIME-BASED PERFORMANCE ANALYSIS")
    print(f"{'='*100}")
    print(f"Sensor: {results['sensor']}")
    print(f"Model: {results['model'].upper()}")
    print(f"Total Test Samples: {results['total_test_samples']}")
    print(f"\nOverall Test Performance:")
    print(f"  R² = {results['overall_metrics']['r2']:.4f}")
    print(f"  RMSE = {results['overall_metrics']['rmse']:.4f} µg/m³")
    print(f"  MAE = {results['overall_metrics']['mae']:.4f} µg/m³")

    print(f"\n{'='*100}")
    print(f"PERFORMANCE BY REGIME (Test Set)")
    print(f"{'='*100}")
    print(f"{'Regime':<12} {'Label':<12} {'Count':<8} {'Mean PM2.5':<12} {'R²':<10} {'RMSE':<10} {'MAE':<10}")
    print(f"{'-'*100}")

    for regime, perf in results['regime_performance'].items():
        print(f"{regime:<12} {perf['regime_label']:<12} {perf['count']:<8} {perf['mean_pm25']:<12.2f} "
              f"{perf['metrics']['r2']:<10.4f} {perf['metrics']['rmse']:<10.4f} {perf['metrics']['mae']:<10.4f}")

    print(f"\n{'='*100}")
    print(f"TRAINING REGIME STATISTICS")
    print(f"{'='*100}")
    print(f"{'Regime':<12} {'Label':<12} {'Count':<8} {'Mean PM2.5':<12} {'Std PM2.5':<12}")
    print(f"{'-'*100}")

    for regime, stats in results['regime_stats_train'].items():
        print(f"{regime:<12} {stats['label']:<12} {stats['count']:<8} {stats['mean_pm25']:<12.2f} {stats['std_pm25']:<12.2f}")

    print(f"{'='*100}\n")


def create_regime_comparison_table(data_path: Path, sensors: List[str], model_names: List[str]) -> pd.DataFrame:
    """
    Create a comprehensive table comparing model performance across sensors and regimes.

    Args:
        data_path: Path to the data file
        sensors: List of sensor names
        model_names: List of model names

    Returns:
        DataFrame with regime-specific metrics for all sensors and models
    """
    all_results = []

    for sensor in sensors:
        for model_name in model_names:
            try:
                results = analyze_model_performance_by_regime(data_path, sensor, model_name)

                # Overall metrics row
                all_results.append({
                    'Sensor': sensor,
                    'Model': model_name.upper(),
                    'Regime': 'Overall',
                    'Regime_Label': 'All',
                    'Test_Count': results['total_test_samples'],
                    'Mean_PM2.5': '-',
                    'R²': results['overall_metrics']['r2'],
                    'RMSE': results['overall_metrics']['rmse'],
                    'MAE': results['overall_metrics']['mae']
                })

                # Regime-specific rows
                for regime, perf in results['regime_performance'].items():
                    all_results.append({
                        'Sensor': sensor,
                        'Model': model_name.upper(),
                        'Regime': f"Regime_{regime}",
                        'Regime_Label': perf['regime_label'],
                        'Test_Count': perf['count'],
                        'Mean_PM2.5': f"{perf['mean_pm25']:.2f}",
                        'R²': perf['metrics']['r2'],
                        'RMSE': perf['metrics']['rmse'],
                        'MAE': perf['metrics']['mae']
                    })

            except Exception as e:
                print(f"Error processing {sensor} - {model_name}: {e}")
                continue

    df = pd.DataFrame(all_results)
    return df


def print_regime_comparison_table(df: pd.DataFrame):
    """Pretty print the regime comparison table"""
    print(f"\n{'='*140}")
    print(f"MODEL PERFORMANCE COMPARISON ACROSS SENSORS AND REGIMES (Test Set)")
    print(f"{'='*140}")
    print(f"{'Sensor':<15} {'Model':<15} {'Regime':<12} {'Label':<12} {'Count':<8} {'Mean PM2.5':<12} {'R²':<10} {'RMSE':<10} {'MAE':<10}")
    print(f"{'-'*140}")

    for _, row in df.iterrows():
        print(f"{row['Sensor']:<15} {row['Model']:<15} {row['Regime']:<12} {row['Regime_Label']:<12} "
              f"{row['Test_Count']:<8} {str(row['Mean_PM2.5']):<12} "
              f"{row['R²']:<10.4f} {row['RMSE']:<10.4f} {row['MAE']:<10.4f}")

    print(f"{'='*140}\n")


def create_scatter_plot(predictions_dict: Dict, output_path: str = "ml_scatter_plots.png", title: str = "Model Calibration Performance"):
    """
    Create scatter plots for train/val/test predictions

    predictions_dict: {sensor: {split: {'y_true': array, 'y_pred': array, 'metrics': (r2, rmse, mae)}}}
    """
    sensors = list(predictions_dict.keys())
    n_sensors = len(sensors)

    fig, axes = plt.subplots(1, n_sensors, figsize=(6*n_sensors, 5))
    if n_sensors == 1:
        axes = [axes]

    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    for idx, (sensor, ax) in enumerate(zip(sensors, axes)):
        data = predictions_dict[sensor]

        # Use test split for scatter plot
        y_true = data['test']['y_true']
        y_pred = data['test']['y_pred']
        r2, rmse, mae = data['test']['metrics']
        model_name = data.get('model_name', 'Model')

        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=20, edgecolors='k', linewidths=0.3)

        # 1:1 line
        max_val = max(y_true.max(), y_pred.max())
        min_val = min(y_true.min(), y_pred.min())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')

        # Labels and formatting
        ax.set_xlabel('Reference PM2.5 (µg/m3)', fontsize=11)
        ax.set_ylabel(f'Predicted PM2.5 (µg/m3)', fontsize=11)
        ax.set_title(f'{sensor}\n{model_name}', fontsize=12, fontweight='bold')

        # Panel label (above metrics box)
        ax.text(0.02, 0.98, panel_labels[idx], transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Statistics box (below panel label)
        textstr = f'R2 = {r2:.4f}\nRMSE = {rmse:.2f} µg/m3\nMAE = {mae:.2f} µg/m3'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.85, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')

    # fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved scatter plot to {output_path}")
    plt.close()


# deep learning plots
# def plot_learning_curves(data_path: Path, sensors: List[str], models: List[str], 
#                          output_dir: str = "."):
#     """
#     Generate Figure 4.11: Learning curves - one figure per model
    
#     Args:
#         data_path: Path to data file
#         sensors: List of sensor names
#         models: List of model names (should be ['lstm', 'transformer', 'cnn_lstm'])
#         output_dir: Directory to save figures
#     """
#     # Smaller font sizes
#     plt.rcParams['font.size'] = 8
#     plt.rcParams['axes.labelsize'] = 9
#     plt.rcParams['axes.titlesize'] = 10
#     plt.rcParams['xtick.labelsize'] = 8
#     plt.rcParams['ytick.labelsize'] = 8
#     plt.rcParams['legend.fontsize'] = 7
    
#     n_sensors = len(sensors)
#     panel_labels = ['(a)', '(b)', '(c)']
    
#     # Create one figure per model
#     for model_idx, model_type in enumerate(models):
#         fig, axes = plt.subplots(1, n_sensors, figsize=(14, 4))
        
#         if n_sensors == 1:
#             axes = [axes]
        
#         for col_idx, sensor in enumerate(sensors):
#             ax = axes[col_idx]
            
#             print(f"Training {model_type} for {sensor} to get learning curves...")
            
#             # Run training to get history
#             model, history, metrics = run_calibration_pipeline(
#                 data_path, sensor, model_type=model_type, return_predictions=False
#             )
            
#             if history is not None:
#                 epochs = range(1, len(history.history['loss']) + 1)
#                 train_loss = history.history['loss']
#                 val_loss = history.history['val_loss']
                
#                 # Plot with log scale
#                 ax.plot(epochs, train_loss, '-', linewidth=1.5, label='Training', color='#2E86AB')
#                 ax.plot(epochs, val_loss, '--', linewidth=1.5, label='Validation', color='#A23B72')
                
#                 # Mark early stopping point
#                 best_epoch = np.argmin(val_loss) + 1
#                 ax.axvline(x=best_epoch, color='gray', linestyle=':', linewidth=1, alpha=0.7)
#                 ax.plot(best_epoch, val_loss[best_epoch-1], 'r*', markersize=8)
                
#                 ax.set_yscale('log')
#                 ax.set_xlabel('Epoch', fontsize=9)
#                 ax.set_ylabel('MSE Loss (log scale)', fontsize=9)
#                 ax.grid(True, alpha=0.3, linewidth=0.5)
                
#                 # Sensor name as title
#                 ax.set_title(f'{sensor}', fontsize=10, fontweight='bold')
                
#                 # Panel label
#                 ax.text(0.02, 0.98, panel_labels[col_idx], 
#                        transform=ax.transAxes, fontsize=11, fontweight='bold',
#                        va='top', ha='left',
#                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                
#                 # Legend only on first subplot
#                 if col_idx == 0:
#                     ax.legend(loc='upper right', framealpha=0.9, fontsize=7)
                
#                 # Add convergence info
#                 ax.text(0.98, 0.05, f'Best: Epoch {best_epoch}', 
#                        transform=ax.transAxes, fontsize=7,
#                        va='bottom', ha='right', style='italic',
#                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7))
        
#         # Add overall title for the model
#         fig.suptitle(f'{model_type.upper().replace("_", "-")} Learning Curves', 
#                     fontsize=12, fontweight='bold', y=1.02)
        
#         plt.tight_layout()
#         output_path = f"{output_dir}/figure_4_11_{model_type}_learning_curves.png"
#         plt.savefig(output_path, dpi=300, bbox_inches='tight')
#         print(f"\n✓ Saved {model_type} learning curves to {output_path}")
#         plt.close()
    
#     # Reset font sizes
#     plt.rcParams['font.size'] = 10
#     plt.rcParams['axes.labelsize'] = 11
#     plt.rcParams['axes.titlesize'] = 12

# def plot_temporal_analysis(data_path: Path, sensor: str, models: List[str], 
#                           start_idx: int = 1000, window_hours: int = 168,
#                           zoom_start: int = 72, zoom_hours: int = 24,
#                           output_path: str = "figure_4_12_temporal_analysis.png"):
#     """
#     Generate Figure 4.12: Temporal sequence analysis with three panels
    
#     Args:
#         data_path: Path to data file
#         sensor: Sensor to analyze
#         models: List of model names (should be ['lstm', 'transformer', 'cnn_lstm'])
#         start_idx: Starting index in test set
#         window_hours: Length of window to display (default 168 = 7 days)
#         zoom_start: Hour offset for zoom panel
#         zoom_hours: Hours to show in zoom (default 24)
#         output_path: Where to save the figure
#     """
#     # Smaller font sizes
#     plt.rcParams['font.size'] = 8
#     plt.rcParams['axes.labelsize'] = 9
#     plt.rcParams['axes.titlesize'] = 10
#     plt.rcParams['xtick.labelsize'] = 8
#     plt.rcParams['ytick.labelsize'] = 8
#     plt.rcParams['legend.fontsize'] = 8
    
#     # Collect predictions from all models
#     predictions_data = {}
    
#     print(f"\nGenerating predictions for temporal analysis ({sensor})...")
#     for model_type in models:
#         print(f"  Running {model_type}...")
#         result = run_calibration_pipeline(data_path, sensor, model_type=model_type, 
#                                          return_predictions=True)
#         _, _, metrics, predictions = result
#         predictions_data[model_type] = {
#             'y_true': predictions['test']['y_true'],
#             'y_pred': predictions['test']['y_pred'],
#             'metrics': metrics['test']
#         }
    
#     # Use first model's true values (they're all the same)
#     y_true = predictions_data[models[0]]['y_true']
    
#     # Create time index (assuming hourly data)
#     hours = np.arange(len(y_true))
    
#     # Extract window for plotting
#     end_idx = min(start_idx + window_hours, len(y_true))
#     window_slice = slice(start_idx, end_idx)
#     hours_window = hours[window_slice] - hours[start_idx]
#     y_true_window = y_true[window_slice]
    
#     # Model colors
#     colors = {'lstm': '#2E86AB', 'transformer': '#F77F00', 'cnn_lstm': '#06A77D'}
    
#     fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
#     # Panel A: Time series overlay
#     ax = axes[0]
#     ax.plot(hours_window, y_true_window, 'k-', linewidth=2, label='Reference', zorder=10)
    
#     for model_type in models:
#         y_pred = predictions_data[model_type]['y_pred'][window_slice]
#         r2, rmse, mae = predictions_data[model_type]['metrics']
#         label = f'{model_type.upper().replace("_", "-")} (R²={r2:.3f}, RMSE={rmse:.2f})'
#         ax.plot(hours_window, y_pred, '-', linewidth=1.5, alpha=0.8, 
#                label=label, color=colors[model_type])
    
#     ax.set_ylabel('PM2.5 (μg/m³)', fontsize=9)
#     ax.set_xlabel('Hour', fontsize=9)
#     ax.legend(loc='best', framealpha=0.95, fontsize=8)
#     ax.grid(True, alpha=0.3, linewidth=0.5)
    
#     # Panel label
#     ax.text(0.01, 0.98, '(a)', transform=ax.transAxes, fontsize=12, fontweight='bold',
#            va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
#     # Highlight pollution episode if exists
#     high_pollution = y_true_window > 40
#     if np.any(high_pollution):
#         ax.axhspan(40, y_true_window.max(), alpha=0.1, color='red', zorder=0)
#         ax.text(0.99, 0.98, 'Pollution Episode\n(PM2.5 > 40 μg/m³)', 
#                transform=ax.transAxes, fontsize=7, va='top', ha='right',
#                bbox=dict(boxstyle='round,pad=0.3', facecolor='mistyrose', alpha=0.8))
    
#     # Panel B: Absolute error time series
#     ax = axes[1]
    
#     for model_type in models:
#         y_pred = predictions_data[model_type]['y_pred'][window_slice]
#         abs_error = np.abs(y_true_window - y_pred)
#         ax.plot(hours_window, abs_error, '-', linewidth=1.5, alpha=0.8,
#                label=model_type.upper().replace("_", "-"), color=colors[model_type])
    
#     ax.set_ylabel('Absolute Error (μg/m³)', fontsize=9)
#     ax.set_xlabel('Hour', fontsize=9)
#     ax.legend(loc='best', framealpha=0.95, fontsize=8)
#     ax.grid(True, alpha=0.3, linewidth=0.5)
    
#     # Panel label
#     ax.text(0.01, 0.98, '(b)', transform=ax.transAxes, fontsize=12, fontweight='bold',
#            va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
#     # Add mean error lines
#     for model_type in models:
#         y_pred = predictions_data[model_type]['y_pred'][window_slice]
#         mean_error = np.mean(np.abs(y_true_window - y_pred))
#         ax.axhline(y=mean_error, color=colors[model_type], linestyle=':', 
#                   linewidth=1, alpha=0.5)
    
#     # Panel C: Zoomed view
#     ax = axes[2]
#     zoom_slice = slice(start_idx + zoom_start, start_idx + zoom_start + zoom_hours)
#     hours_zoom = hours[zoom_slice] - hours[start_idx + zoom_start]
#     y_true_zoom = y_true[zoom_slice]
    
#     ax.plot(hours_zoom, y_true_zoom, 'ko-', linewidth=2.5, markersize=4, 
#            label='Reference', zorder=10)
    
#     for model_type in models:
#         y_pred = predictions_data[model_type]['y_pred'][zoom_slice]
#         ax.plot(hours_zoom, y_pred, 'o-', linewidth=1.5, markersize=3, alpha=0.8,
#                label=model_type.upper().replace("_", "-"), color=colors[model_type])
    
#     ax.set_ylabel('PM2.5 (μg/m³)', fontsize=9)
#     ax.set_xlabel('Hour (Relative to Zoom Start)', fontsize=9)
#     ax.legend(loc='best', framealpha=0.95, fontsize=8)
#     ax.grid(True, alpha=0.3, linewidth=0.5)
    
#     # Panel label
#     ax.text(0.01, 0.98, '(c)', transform=ax.transAxes, fontsize=12, fontweight='bold',
#            va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
#     # Highlight rapid changes
#     if len(y_true_zoom) > 1:
#         rate_of_change = np.abs(np.diff(y_true_zoom))
#         max_change_idx = np.argmax(rate_of_change)
#         if rate_of_change[max_change_idx] > 5:
#             ax.axvspan(max_change_idx, max_change_idx+1, alpha=0.15, 
#                       color='orange', zorder=0)
#             ax.text(0.99, 0.02, f'Max change:\n{rate_of_change[max_change_idx]:.1f} μg/m³/hr', 
#                    transform=ax.transAxes, fontsize=7, va='bottom', ha='right',
#                    bbox=dict(boxstyle='round,pad=0.3', facecolor='moccasin', alpha=0.8))
    
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     print(f"✓ Saved temporal analysis to {output_path}")
#     plt.close()
    
#     # Reset font sizes
#     plt.rcParams['font.size'] = 10
#     plt.rcParams['axes.labelsize'] = 11
#     plt.rcParams['axes.titlesize'] = 12

def extract_temporal_analysis_data(y_true_window, predictions_data, models, hours_window, 
                                   y_true_zoom, zoom_slice, start_idx, zoom_start):
    """
    Extract key data points for temporal analysis discussion
    """
    print("\n" + "="*80)
    print(f"TEMPORAL ANALYSIS DATA EXTRACTION FOR DISCUSSION")
    print("="*80)
    
    # 1. Overall performance metrics
    print("\n1. OVERALL MODEL PERFORMANCE:")
    print("-" * 40)
    for model_type in models:
        metrics = predictions_data[model_type]['metrics']
        r2, rmse, mae = metrics
        print(f"{model_type.upper():12}: R²={r2:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}")
    
    # 2. Concentration regime analysis
    print("\n2. CONCENTRATION REGIME ANALYSIS:")
    print("-" * 40)
    clean_mask = y_true_window < 15
    moderate_mask = (y_true_window >= 15) & (y_true_window < 35)
    high_mask = y_true_window >= 35
    
    print(f"Clean conditions (PM2.5 < 15 μg/m³): {np.sum(clean_mask)}/{len(y_true_window)} hours ({100*np.mean(clean_mask):.1f}%)")
    print(f"Moderate conditions (15-35 μg/m³): {np.sum(moderate_mask)}/{len(y_true_window)} hours ({100*np.mean(moderate_mask):.1f}%)")
    print(f"High pollution (PM2.5 ≥ 35 μg/m³): {np.sum(high_mask)}/{len(y_true_window)} hours ({100*np.mean(high_mask):.1f}%)")
    
    # 3. Performance by regime
    print("\n3. PERFORMANCE BY POLLUTION REGIME:")
    print("-" * 40)
    for regime_name, mask in [("Clean", clean_mask), ("Moderate", moderate_mask), ("High", high_mask)]:
        if np.sum(mask) > 0:
            print(f"\n{regime_name} conditions:")
            y_true_regime = y_true_window[mask]
            for model_type in models:
                y_pred_regime = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)][mask]
                mae_regime = np.mean(np.abs(y_true_regime - y_pred_regime))
                rmse_regime = np.sqrt(np.mean((y_true_regime - y_pred_regime)**2))
                within_2 = np.mean(np.abs(y_true_regime - y_pred_regime) <= 2) * 100
                print(f"  {model_type.upper():12}: MAE={mae_regime:.2f}, RMSE={rmse_regime:.2f}, Within ±2μg/m³: {within_2:.1f}%")
    
    # 4. Peak concentration analysis
    print("\n4. PEAK CONCENTRATION ANALYSIS:")
    print("-" * 40)
    peak_threshold = np.percentile(y_true_window, 95)  # Top 5% of concentrations
    peak_mask = y_true_window >= peak_threshold
    peak_indices = np.where(peak_mask)[0]
    
    if len(peak_indices) > 0:
        print(f"Peak threshold (95th percentile): {peak_threshold:.1f} μg/m³")
        print(f"Number of peak hours: {len(peak_indices)}")
        
        y_true_peaks = y_true_window[peak_mask]
        print(f"Peak concentration range: {y_true_peaks.min():.1f} - {y_true_peaks.max():.1f} μg/m³")
        
        for model_type in models:
            y_pred_peaks = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)][peak_mask]
            underprediction = y_true_peaks - y_pred_peaks
            rel_error = (underprediction / y_true_peaks) * 100
            print(f"{model_type.upper():12}: Avg underprediction={np.mean(underprediction):.1f}μg/m³ ({np.mean(rel_error):.1f}%)")
    
    # 5. Rapid change detection
    print("\n5. RAPID CONCENTRATION CHANGES:")
    print("-" * 40)
    concentration_diff = np.diff(y_true_window)
    rapid_change_threshold = 4  # μg/m³/hour
    rapid_increases = concentration_diff > rapid_change_threshold
    rapid_decreases = concentration_diff < -rapid_change_threshold
    
    print(f"Hours with rapid increases (>{rapid_change_threshold} μg/m³/h): {np.sum(rapid_increases)}")
    print(f"Hours with rapid decreases (<-{rapid_change_threshold} μg/m³/h): {np.sum(rapid_decreases)}")
    
    if np.sum(rapid_increases) > 0:
        rapid_increase_indices = np.where(rapid_increases)[0]
        print("\nPerformance during rapid increases:")
        for model_type in models:
            y_pred_window = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)]
            # Look at errors in the hour following rapid increases
            following_errors = []
            for idx in rapid_increase_indices:
                if idx + 1 < len(y_true_window):
                    error = abs(y_true_window[idx + 1] - y_pred_window[idx + 1])
                    following_errors.append(error)
            if following_errors:
                print(f"  {model_type.upper():12}: Avg error after rapid rise: {np.mean(following_errors):.1f} μg/m³")
    
    # 6. Diurnal pattern analysis
    print("\n6. DIURNAL PATTERN ANALYSIS:")
    print("-" * 40)
    hours_of_day = hours_window % 24
    morning_rush = (hours_of_day >= 6) & (hours_of_day <= 9)
    evening_rush = (hours_of_day >= 18) & (hours_of_day <= 21)
    
    print(f"Morning rush hours (6-9 AM): {np.sum(morning_rush)} observations")
    print(f"Evening rush hours (6-9 PM): {np.sum(evening_rush)} observations")
    
    for period_name, mask in [("Morning rush", morning_rush), ("Evening rush", evening_rush)]:
        if np.sum(mask) > 0:
            print(f"\n{period_name} performance:")
            y_true_period = y_true_window[mask]
            for model_type in models:
                y_pred_period = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)][mask]
                correlation = np.corrcoef(y_true_period, y_pred_period)[0, 1]
                mae_period = np.mean(np.abs(y_true_period - y_pred_period))
                print(f"  {model_type.upper():12}: Correlation={correlation:.3f}, MAE={mae_period:.2f}")
    
    # 7. Error clustering analysis
    print("\n7. ERROR CLUSTERING ANALYSIS:")
    print("-" * 40)
    for model_type in models:
        y_pred_window = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)]
        errors = np.abs(y_true_window - y_pred_window)
        
        # Calculate error autocorrelation (lag-1)
        if len(errors) > 1:
            error_autocorr = np.corrcoef(errors[:-1], errors[1:])[0, 1]
            print(f"{model_type.upper():12}: Error autocorrelation (lag-1): {error_autocorr:.3f}")
    
    # 8. Zoom window detailed analysis
    print("\n8. ZOOM WINDOW DETAILED ANALYSIS:")
    print("-" * 40)
    zoom_start_hour = start_idx + zoom_start
    zoom_end_hour = zoom_start_hour + 24
    
    print(f"Zoom window: Hours {zoom_start_hour}-{zoom_end_hour}")
    print(f"Reference concentration range: {y_true_zoom.min():.1f} - {y_true_zoom.max():.1f} μg/m³")
    
    # Find the pollution episode in zoom window
    max_conc_idx = np.argmax(y_true_zoom)
    max_concentration = y_true_zoom[max_conc_idx]
    
    print(f"Peak concentration occurs at hour {max_conc_idx} (relative): {max_concentration:.1f} μg/m³")
    
    for model_type in models:
        y_pred_zoom = predictions_data[model_type]['y_pred'][zoom_slice]
        pred_at_peak = y_pred_zoom[max_conc_idx]
        error_at_peak = abs(max_concentration - pred_at_peak)
        rel_error_at_peak = (error_at_peak / max_concentration) * 100
        
        print(f"{model_type.upper():12}: Predicted={pred_at_peak:.1f}, Error={error_at_peak:.1f} ({rel_error_at_peak:.1f}%)")
    
    # 9. Model comparison summary
    print("\n9. MODEL COMPARISON SUMMARY:")
    print("-" * 40)
    
    # Overall MAE comparison
    overall_maes = {}
    for model_type in models:
        y_pred_window = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)]
        overall_mae = np.mean(np.abs(y_true_window - y_pred_window))
        overall_maes[model_type] = overall_mae
    
    best_model = min(overall_maes.keys(), key=lambda x: overall_maes[x])
    print(f"Best overall MAE: {best_model.upper()} ({overall_maes[best_model]:.2f} μg/m³)")
    
    # High pollution performance
    if np.sum(high_mask) > 0:
        high_maes = {}
        for model_type in models:
            y_pred_high = predictions_data[model_type]['y_pred'][start_idx:start_idx+len(y_true_window)][high_mask]
            high_mae = np.mean(np.abs(y_true_window[high_mask] - y_pred_high))
            high_maes[model_type] = high_mae
        
        best_high_model = min(high_maes.keys(), key=lambda x: high_maes[x])
        print(f"Best high pollution MAE: {best_high_model.upper()} ({high_maes[best_high_model]:.2f} μg/m³)")
    
    print("\n" + "="*80)
    print("END OF TEMPORAL ANALYSIS DATA EXTRACTION")
    print("="*80)

def plot_learning_curves_option1(data_path: Path, sensors: List[str], models: List[str], 
                                  output_path: str = "figure_4_11_option1_all_models.png"):
    """
    OPTION 1: All models and sensors on ONE figure (3×3 grid)
    """
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 7
    
    n_sensors = len(sensors)
    n_models = len(models)
    
    fig, axes = plt.subplots(n_models, n_sensors, figsize=(14, 10))
    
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

            # Try to load saved artifacts first
            artifacts = load_model_artifacts(sensor, model_type)

            if artifacts is not None and artifacts.get('history') is not None:
                print(f"Using saved artifacts for {model_type} ({sensor})...")
                history_dict = artifacts['history']
            else:
                print(f"Training {model_type} for {sensor}...")
                model, history, metrics, artifacts = run_calibration_pipeline(
                    data_path, sensor, model_type=model_type, return_predictions=False
                )
                history_dict = history.history if history is not None else None

            if history_dict is not None:
                epochs = range(1, len(history_dict['loss']) + 1)
                train_loss = history_dict['loss']
                val_loss = history_dict['val_loss']
                
                ax.plot(epochs, train_loss, '-', linewidth=1.5, label='Training', color='#2E86AB')
                ax.plot(epochs, val_loss, '--', linewidth=1.5, label='Validation', color='#A23B72')
                
                best_epoch = np.argmin(val_loss) + 1
                ax.axvline(x=best_epoch, color='gray', linestyle=':', linewidth=1, alpha=0.7)
                ax.plot(best_epoch, val_loss[best_epoch-1], 'r*', markersize=8)
                
                ax.set_yscale('log')
                ax.set_xlabel('Epoch', fontsize=9)
                ax.set_ylabel('MSE Loss (log scale)', fontsize=9)
                ax.grid(True, alpha=0.3, linewidth=0.5)
                
                # Sensor name on top row
                if row_idx == 0:
                    ax.set_title(f'{sensor}', fontsize=10, fontweight='bold')
                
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
                
                if row_idx == 0 and col_idx == 0:
                    ax.legend(loc='upper right', framealpha=0.9, fontsize=7)
                
                ax.text(0.98, 0.05, f'Best: Epoch {best_epoch}', 
                       transform=ax.transAxes, fontsize=7,
                       va='bottom', ha='right', style='italic',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved Option 1 (all models 3×3 grid) to {output_path}")
    plt.close()
    
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12

def plot_learning_curves_option2(data_path: Path, sensors: List[str], models: List[str], 
                                  output_dir: str = "."):
    """
    OPTION 2: Separate figure per model (3 figures, each 1×3)
    """
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 7
    
    n_sensors = len(sensors)
    panel_labels = ['(a)', '(b)', '(c)']
    
    for model_idx, model_type in enumerate(models):
        fig, axes = plt.subplots(1, n_sensors, figsize=(14, 4.5))
        
        if n_sensors == 1:
            axes = [axes]
        
        for col_idx, sensor in enumerate(sensors):
            ax = axes[col_idx]

            # Try to load saved artifacts first
            artifacts = load_model_artifacts(sensor, model_type)

            if artifacts is not None and artifacts.get('history') is not None:
                print(f"Using saved artifacts for {model_type} ({sensor})...")
                history_dict = artifacts['history']
            else:
                print(f"Training {model_type} for {sensor}...")
                model, history, metrics, artifacts = run_calibration_pipeline(
                    data_path, sensor, model_type=model_type, return_predictions=False
                )
                history_dict = history.history if history is not None else None

            if history_dict is not None:
                epochs = range(1, len(history_dict['loss']) + 1)
                train_loss = history_dict['loss']
                val_loss = history_dict['val_loss']
                
                ax.plot(epochs, train_loss, '-', linewidth=1.5, label='Training', color='#2E86AB')
                ax.plot(epochs, val_loss, '--', linewidth=1.5, label='Validation', color='#A23B72')
                
                best_epoch = np.argmin(val_loss) + 1
                ax.axvline(x=best_epoch, color='gray', linestyle=':', linewidth=1, alpha=0.7)
                ax.plot(best_epoch, val_loss[best_epoch-1], 'r*', markersize=8)
                
                ax.set_yscale('log')
                ax.set_xlabel('Epoch', fontsize=9)
                ax.set_ylabel('MSE Loss (log scale)', fontsize=9)
                ax.grid(True, alpha=0.3, linewidth=0.5)
                
                ax.set_title(f'{sensor}', fontsize=10, fontweight='bold')
                
                ax.text(0.02, 0.98, panel_labels[col_idx], 
                       transform=ax.transAxes, fontsize=11, fontweight='bold',
                       va='top', ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                
                if col_idx == 0:
                    ax.legend(loc='upper right', framealpha=0.9, fontsize=7)
                
                ax.text(0.98, 0.05, f'Best: Epoch {best_epoch}', 
                       transform=ax.transAxes, fontsize=7,
                       va='bottom', ha='right', style='italic',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7))
        
        # fig.suptitle(f'{model_type.upper().replace("_", "-")} Learning Curves', 
        #             fontsize=12, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        output_path = f"{output_dir}/figure_4_11_option2_{model_type}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Option 2 ({model_type}) to {output_path}")
        plt.close()
    
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12

def plot_temporal_analysis_option1(data_path: Path, sensor: str, models: List[str],
                                    start_idx: int = 1000, window_hours: int = 168,
                                    zoom_start: int = 72, zoom_hours: int = 24,
                                    output_path: str = "figure_4_12_option1_one_sensor.png"):
    """
    OPTION 1: All models on ONE sensor (current version - 3 panels)
    """
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 8
    
    predictions_data = {}

    print(f"\nGenerating predictions for temporal analysis ({sensor})...")

    for model_type in models:
        # Try to load saved artifacts first
        artifacts = load_model_artifacts(sensor, model_type)

        if artifacts is not None and 'predictions' in artifacts:
            print(f"  Using saved artifacts for {model_type}...")
            predictions_data[model_type] = {
                'y_true': artifacts['predictions']['test']['y_true'],
                'y_pred': artifacts['predictions']['test']['y_pred'],
                'metrics': calc_metrics(
                    artifacts['predictions']['test']['y_true'],
                    artifacts['predictions']['test']['y_pred']
                )
            }
        else:
            print(f"  Artifacts not found. Generating predictions for {model_type}...")
            # Need to retrain/reload and generate predictions
            df = load_and_clean(data_path)
            dfc, features = create_features(df, sensor)
            X = dfc[features].values
            y = dfc[TARGET_COL].values

            X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, shuffle=False)

            temp_regime_model = RegimeBasedCalibrator(n_regimes=3)
            regime_labels, _ = temp_regime_model.identify_regimes(X_train_raw, y_train_raw)

            train_indices, val_indices = [], []
            for regime in range(3):
                regime_mask = regime_labels == regime
                regime_indices = np.where(regime_mask)[0]
                if len(regime_indices) > 10:
                    split_idx = int(len(regime_indices) * 0.8)
                    train_indices.extend(list(regime_indices[:split_idx]))
                    val_indices.extend(list(regime_indices[split_idx:]))
                else:
                    train_indices.extend(list(regime_indices))

            train_indices = np.array(train_indices)
            X_train_split = X_train_raw[train_indices]
            y_train_split = y_train_raw[train_indices]

            scaler_X = RobustScaler().fit(X_train_split)
            scaler_y = RobustScaler().fit(y_train_split.reshape(-1, 1))

            X_test_scaled = scaler_X.transform(X_test_raw)
            X_test_seq = sequence_builder(X_test_scaled, SEQ_LENGTH)

            try:
                model = load_model(sensor, model_type)
                y_test_pred_scaled = model.predict(X_test_seq, verbose=0)
                y_test_pred = np.squeeze(scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1)))
                metrics = calc_metrics(y_test_raw, y_test_pred)
                predictions_data[model_type] = {
                    'y_true': y_test_raw,
                    'y_pred': y_test_pred,
                    'metrics': metrics
                }
                print(f"    ✓ Loaded and generated predictions")
            except FileNotFoundError:
                print(f"    ✗ Model not found!")
                return
    
    y_true = predictions_data[models[0]]['y_true']
    hours = np.arange(len(y_true))
    
    end_idx = min(start_idx + window_hours, len(y_true))
    window_slice = slice(start_idx, end_idx)
    hours_window = hours[window_slice] - hours[start_idx]
    y_true_window = y_true[window_slice]
    
    colors = {'lstm': '#2E86AB', 'transformer': '#F77F00', 'cnn_lstm': '#06A77D'}
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Panel A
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
    
    ax.text(0.01, 0.98, '(a)', transform=ax.transAxes, fontsize=12, fontweight='bold',
           va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    high_pollution = y_true_window > 40
    if np.any(high_pollution):
        ax.axhspan(40, y_true_window.max(), alpha=0.1, color='red', zorder=0)
    
    # Panel B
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
    
    ax.text(0.01, 0.98, '(b)', transform=ax.transAxes, fontsize=12, fontweight='bold',
           va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    # Panel C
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
    
    ax.text(0.01, 0.98, '(c)', transform=ax.transAxes, fontsize=12, fontweight='bold',
           va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    plt.tight_layout()
    extract_temporal_analysis_data(
        y_true_window=y_true_window,
        predictions_data=predictions_data,
        models=models,
        hours_window=hours_window,
        y_true_zoom=y_true_zoom,
        zoom_slice=zoom_slice,
        start_idx=start_idx,
        zoom_start=zoom_start
    )
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved Option 1 (one sensor: {sensor}) to {output_path}")
    plt.close()
    
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12

def plot_temporal_analysis_option2(data_path: Path, sensors: List[str], models: List[str],
                                    start_idx: int = 1000, window_hours: int = 168,
                                    zoom_start: int = 72, zoom_hours: int = 24,
                                    output_dir: str = "."):
    """
    OPTION 2: Separate figure per sensor (3 figures, each showing all models)
    """
    for sensor in sensors:
        output_path = f"{output_dir}/figure_4_12_option2_{sensor}.png"
        plot_temporal_analysis_option1(data_path, sensor, models, 
                                      start_idx, window_hours, zoom_start, zoom_hours,
                                      output_path)
# Add to main() function:

def extract_learning_curve_stats(data_path: Path, sensors: List[str], models: List[str]) -> None:
    """
    Prints precise learning curve metrics for each model-sensor pair.
    """
    print("\n=== LEARNING CURVE SUMMARY ===\n")
    for model_type in models:
        for sensor in sensors:
            artifacts = load_model_artifacts(sensor, model_type)
            if artifacts is None or artifacts.get('history') is None:
                print(f"[!] Missing history for {model_type} ({sensor})")
                continue

            history = artifacts['history']
            train_loss = np.array(history['loss'])
            val_loss = np.array(history['val_loss'])

            best_epoch = int(np.argmin(val_loss) + 1)
            best_train_loss = float(train_loss[best_epoch - 1])
            best_val_loss = float(val_loss[best_epoch - 1])
            final_train_loss = float(train_loss[-1])
            final_val_loss = float(val_loss[-1])
            val_volatility = np.std(val_loss) / np.mean(val_loss)
            ratio = best_val_loss / best_train_loss if best_train_loss > 0 else np.nan

            print(f"{sensor} | {model_type.upper()}")
            print(f"  • Best epoch: {best_epoch}")
            print(f"  • Train loss (best): {best_train_loss:.4f}")
            print(f"  • Val loss (best):   {best_val_loss:.4f}")
            print(f"  • Val/Train ratio:   {ratio:.2f}×")
            print(f"  • Final train loss:  {final_train_loss:.4f}")
            print(f"  • Final val loss:    {final_val_loss:.4f}")
            print(f"  • Validation volatility: {val_volatility:.3f}\n")
    print("=== END OF SUMMARY ===\n")


def compute_seasonal_metrics(data_path: Path, sensors: List[str], models: List[str]):
    """
    Compute model performance metrics (R², MAE) by season on the test set.
    Seasons for Ghana:
    - Dry Harmattan: Nov-Mar
    - Wet (Major): Apr-Jul
    - Dry (Minor): Aug-Oct
    
    Prints a table per model, averaged across sensors if multiple.
    """
    from sklearn.metrics import r2_score, mean_absolute_error
    
    seasonal_results = {}
    
    # def get_season(month: int) -> str:
    #     if month in [11, 12, 1, 2, 3]:
    #         return "Dry Harmattan"
    #     elif month in [4, 5, 6, 7]:
    #         return "Wet (Major)"
    #     elif month in [8, 9, 10]:
    #         return "Dry (Minor)"
    #     return "Unknown"

    def get_season(month: int) -> str:
        if month in [11, 12, 1, 2, 3]:
            return "Harmattan"
        elif month in [4, 5, 6, 7, 8, 9, 10]:
            return "Rainy"
        return "Unknown"
    
    # Load full data once
    df = load_and_clean(data_path)
    
    for model_type in models:
        seasonal_maes = {"Dry Harmattan": [], "Wet (Major)": [], "Dry (Minor)": []}
        seasonal_r2s = {"Dry Harmattan": [], "Wet (Major)": [], "Dry (Minor)": []}
        seasonal_nobs = {"Dry Harmattan": 0, "Wet (Major)": 0, "Dry (Minor)": 0}
        
        for sensor in sensors:
            # Re-create features to get datetime-aligned DF
            dfc, _ = create_features(df, sensor)
            
            # Replicate test split (last 20%, shuffle=False)
            test_start = int(0.8 * len(dfc))
            test_df = dfc.iloc[test_start:].copy()
            
            # Load test predictions from artifacts
            artifacts = load_model_artifacts(sensor, model_type)
            if artifacts is None or 'predictions' not in artifacts:
                print(f"[!] Missing artifacts for {model_type} ({sensor}) - skipping")
                continue
            
            y_true = artifacts['predictions']['test']['y_true']
            y_pred = artifacts['predictions']['test']['y_pred']
            
            # Ensure lengths match
            if len(y_true) != len(test_df):
                print(f"[!] Length mismatch for {sensor} - skipping")
                continue
            
            test_df['y_pred'] = y_pred
            
            # Assign seasons
            test_df['season'] = test_df[DATETIME_COL].dt.month.apply(get_season)
            
            # Group by season and compute metrics
            for season, group in test_df.groupby('season'):
                if season == "Unknown":
                    continue
                y_true_season = group[TARGET_COL].values
                y_pred_season = group['y_pred'].values
                n_obs = len(y_true_season)
                
                if n_obs > 0:
                    r2 = r2_score(y_true_season, y_pred_season)
                    mae = mean_absolute_error(y_true_season, y_pred_season)
                    
                    seasonal_r2s[season].append(r2)
                    seasonal_maes[season].append(mae)
                    seasonal_nobs[season] += n_obs
        
        # Average across sensors
        avg_results = {}
        for season in seasonal_maes.keys():
            if seasonal_maes[season]:
                avg_mae = np.mean(seasonal_maes[season])
                avg_r2 = np.mean(seasonal_r2s[season])
                n_obs = seasonal_nobs[season]
                avg_results[season] = {
                    "N_obs": n_obs,
                    "R²": round(avg_r2, 3),
                    "MAE (μg/m³)": round(avg_mae, 2),
                    "Dominant Conditions": "High dust, low RH" if season == "Dry Harmattan" else 
                                           "High RH, rain" if season == "Wet (Major)" else 
                                           "Moderate conditions"
                }
        
        seasonal_results[model_type] = avg_results
        
        # Print table for this model
        print(f"\n=== Seasonal Metrics for {model_type.upper()} (Averaged Across Sensors) ===")
        print("Season | Duration | N_obs | R² | MAE (μg/m³) | Dominant Conditions")
        print("--------------------|----------------|-------|-------|-------------|---------------------")
        for season, data in avg_results.items():
            duration = "Nov-Mar" if season == "Dry Harmattan" else "Apr-Jul" if season == "Wet (Major)" else "Aug-Oct"
            print(f"{season} | {duration} | {data['N_obs']} | {data['R²']} | {data['MAE (μg/m³)']} | {data['Dominant Conditions']}")
    
    return seasonal_results

# def compare_models_statistically(predictions_dict, baseline_model: str, hybrid_model: str):
#     """
#     Perform paired t-tests comparing baseline and hybrid models across sensors.
    
#     Args:
#         predictions_dict (dict): Nested dictionary structured as:
#             {
#                 'SENSOR_NAME': {
#                     'test': {
#                         'y_true': np.array([...]),
#                         'y_pred': np.array([...]),
#                         'metrics': (r2, rmse, mae)
#                     },
#                     'model_name': str
#                 }
#             }
#         baseline_model (str): Name of the baseline model to compare (e.g., 'xgboost', 'lstm', 'transformer').
#         hybrid_model (str): Name of the hybrid model (e.g., 'lstm_transformer').
        
#     Returns:
#         dict: Per-sensor p-values and mean MAE differences.
#     """
#     results = {}
#     for sensor, data in predictions_dict.items():
#         test_data = data['test']
#         y_true = np.array(test_data['y_true'])

#         # Extract predictions for the baseline and hybrid models
#         y_pred_baseline = np.array(test_data['y_pred'].get(baseline_model))
#         y_pred_hybrid = np.array(test_data['y_pred'].get(hybrid_model))

#         if y_pred_baseline is None or y_pred_hybrid is None:
#             print(f"Skipping {sensor} – missing predictions for baseline or hybrid model")
#             continue

#         # Compute per-sample absolute errors
#         abs_error_baseline = np.abs(y_true - y_pred_baseline)
#         abs_error_hybrid = np.abs(y_true - y_pred_hybrid)

#         # Paired t-test
#         t_stat, p_value = ttest_rel(abs_error_baseline, abs_error_hybrid)

#         # Mean MAE difference
#         mean_diff = np.mean(abs_error_baseline - abs_error_hybrid)

#         results[sensor] = {
#             'p_value': p_value,
#             'mean_abs_error_diff': mean_diff,
#             'baseline_mae': np.mean(abs_error_baseline),
#             'hybrid_mae': np.mean(abs_error_hybrid)
#         }

#     return results
def compute_seasonal_metrics(data_path: Path, sensors: List[str], models: List[str]):
    """
    Compute model performance metrics (R², MAE) by season on the test set.
    Simplified to two seasons for Ghana:
    - Harmattan (Dry): Nov-Mar
    - Rainy: Apr-Oct (combines major wet Apr-Jul and minor dry Aug-Oct)
    
    Prints a table per model, averaged across sensors if multiple.
    """
    from sklearn.metrics import r2_score, mean_absolute_error
    
    seasonal_results = {}
    
    def get_season(month: int) -> str:
        if month in [11, 12, 1, 2, 3]:
            return "Harmattan (Dry)"
        elif month in [4, 5, 6, 7, 8, 9, 10]:
            return "Rainy"
        return "Unknown"
    
    # Load full data once
    df = load_and_clean(data_path)
    
    for model_type in models:
        seasonal_maes = {"Harmattan (Dry)": [], "Rainy": []}
        seasonal_r2s = {"Harmattan (Dry)": [], "Rainy": []}
        seasonal_nobs = {"Harmattan (Dry)": 0, "Rainy": 0}
        
        for sensor in sensors:
            # Re-create features to get datetime-aligned DF
            dfc, _ = create_features(df, sensor)
            
            # Replicate test split (last 20%, shuffle=False)
            test_start = int(0.8 * len(dfc))
            test_df = dfc.iloc[test_start:].copy()
            
            # Load test predictions from artifacts
            artifacts = load_model_artifacts(sensor, model_type)
            if artifacts is None or 'predictions' not in artifacts:
                print(f"[!] Missing artifacts for {model_type} ({sensor}) - skipping")
                continue
            
            y_true = artifacts['predictions']['test']['y_true']
            y_pred = artifacts['predictions']['test']['y_pred']
            
            # Ensure lengths match
            if len(y_true) != len(test_df):
                print(f"[!] Length mismatch for {sensor} - skipping")
                continue
            
            test_df['y_pred'] = y_pred
            
            # Assign seasons
            test_df['season'] = test_df[DATETIME_COL].dt.month.apply(get_season)
            
            # Group by season and compute metrics
            for season, group in test_df.groupby('season'):
                if season == "Unknown":
                    continue
                y_true_season = group[TARGET_COL].values
                y_pred_season = group['y_pred'].values
                n_obs = len(y_true_season)
                
                if n_obs > 0:
                    r2 = r2_score(y_true_season, y_pred_season)
                    mae = mean_absolute_error(y_true_season, y_pred_season)
                    
                    seasonal_r2s[season].append(r2)
                    seasonal_maes[season].append(mae)
                    seasonal_nobs[season] += n_obs
        
        # Average across sensors
        avg_results = {}
        for season in seasonal_maes.keys():
            if seasonal_maes[season]:
                avg_mae = np.mean(seasonal_maes[season])
                avg_r2 = np.mean(seasonal_r2s[season])
                n_obs = seasonal_nobs[season]
                avg_results[season] = {
                    "N_obs": n_obs,
                    "R²": round(avg_r2, 3),
                    "MAE (μg/m³)": round(avg_mae, 2),
                    "Dominant Conditions": "High dust, low RH" if season == "Harmattan (Dry)" else 
                                           "High RH, rain (major); moderate in minor dry"
                }
        
        seasonal_results[model_type] = avg_results
        
        # Print table for this model
        print(f"\n=== Seasonal Metrics for {model_type.upper()} (Averaged Across Sensors) ===")
        print("Season | Duration | N_obs | R² | MAE (μg/m³) | Dominant Conditions")
        print("--------------------|----------------|-------|-------|-------------|---------------------")
        for season, data in avg_results.items():
            duration = "Nov-Mar" if season == "Harmattan (Dry)" else "Apr-Oct"
            print(f"{season} | {duration} | {data['N_obs']} | {data['R²']} | {data['MAE (μg/m³)']} | {data['Dominant Conditions']}")
    
    return seasonal_results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-learning-summary", action="store_true", help="Print detailed learning curve stats per sensor and model")

    parser.add_argument("--data", type=str, default="./data/afriset_12_months_data.xlsx")
    parser.add_argument("--sensors", nargs="+", default=["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"])
    parser.add_argument("--models", nargs="+", default=["mlr", "rf", "svm", "xgboost",'lstm', 'transformer','lstm_transformer']) # "mlr", "rf", "svm", "xgboost",'lstm', 'transformer','lstm_transformer', 
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--list-saved", action="store_true")
    parser.add_argument("--delete", nargs="*", default=[])
    parser.add_argument("--generate-plots", action="store_true", help="Generate scatter plots for specified models")
    parser.add_argument("--plot-output", type=str, default="ml_scatter_plots.png", help="Output path for scatter plots")
    parser.add_argument("--generate-learning-curves", action="store_true", help="Generate Figure 4.11 (learning curves)")
    parser.add_argument("--generate-temporal-analysis", action="store_true", help="Generate Figure 4.12 (temporal analysis)")
    parser.add_argument("--temporal-sensor", type=str, default="AVO_002_PM2.5", help="Sensor for temporal analysis")
    parser.add_argument("--temporal-start", type=int, default=1000, help="Start index for temporal window")
    args = parser.parse_args()
    data_path = Path(args.data)
    if args.list_saved:
        print(json.dumps(load_all_saved_models(), indent=2))
        return
    for del_item in args.delete:
        if ":" in del_item:
            sensor, model_name = del_item.split(":", 1)
            delete_model(sensor, model_name)
        else:
            print("delete items must be in SENSOR:MODEL format")
    saved_overview = load_all_saved_models()

    # For generating plots
    predictions_for_plots = {}

    for sensor in args.sensors:
        print(f"\n=== SENSOR: {sensor} ===")
        for model_type in args.models:
            exists, path = model_exists(sensor, model_type)
            is_deep = model_type not in ["rf", "svm", "mlr", "xgboost"]
            if args.load_only:
                if exists:
                    try:
                        loaded = load_model(sensor, model_type)
                        all_metrics = load_metrics_file(sensor_dir := SAVE_DIR / sensor)
                        if model_type in all_metrics and "history" in all_metrics[model_type]:
                            latest_metrics = all_metrics[model_type]["history"][-1]["metrics"]
                            train_m = latest_metrics["train"]
                            val_m = latest_metrics["val"]
                            test_m = latest_metrics["test"]
                            print(f"✅ {model_type.upper()}:")
                            print(f"   TRAIN: R²={train_m['r2']:.4f}, RMSE={train_m['rmse']:.4f}, MAE={train_m['mae']:.4f}")
                            print(f"   VAL:   R²={val_m['r2']:.4f}, RMSE={val_m['rmse']:.4f}, MAE={val_m['mae']:.4f}")
                            print(f"   TEST:  R²={test_m['r2']:.4f}, RMSE={test_m['rmse']:.4f}, MAE={test_m['mae']:.4f}")
                        else:
                            print(f"Loaded {model_type} for {sensor} from {path}")
                    except Exception as e:
                        print(f"Failed to load {model_type} for {sensor}: {e}")
                else:
                    print(f"No saved {model_type} for {sensor}")
                continue
            if exists and not args.force_retrain:
                try:
                    _ = load_model(sensor, model_type)
                    # Load and display metrics
                    all_metrics = load_metrics_file(sensor_dir := SAVE_DIR / sensor)
                    if model_type in all_metrics and "history" in all_metrics[model_type]:
                        latest_metrics = all_metrics[model_type]["history"][-1]["metrics"]
                        train_m = latest_metrics["train"]
                        val_m = latest_metrics["val"]
                        test_m = latest_metrics["test"]
                        print(f"✅ {model_type.upper()}:")
                        print(f"   TRAIN: R²={train_m['r2']:.4f}, RMSE={train_m['rmse']:.4f}, MAE={train_m['mae']:.4f}")
                        print(f"   VAL:   R²={val_m['r2']:.4f}, RMSE={val_m['rmse']:.4f}, MAE={val_m['mae']:.4f}")
                        print(f"   TEST:  R²={test_m['r2']:.4f}, RMSE={test_m['rmse']:.4f}, MAE={test_m['mae']:.4f}")

                        # If generating plots, need to get predictions even from existing model
                        if args.generate_plots:
                            print(f"   Generating predictions for plotting...")
                            result = run_calibration_pipeline(data_path, sensor, model_type=model_type, return_predictions=True)
                            _, _, _, predictions, _ = result
                            if sensor not in predictions_for_plots:
                                predictions_for_plots[sensor] = {}
                            predictions_for_plots[sensor] = {
                                'test': {
                                    'y_true': predictions['test']['y_true'],
                                    'y_pred': predictions['test']['y_pred'],
                                    'metrics': (test_m['r2'], test_m['rmse'], test_m['mae'])
                                },
                                'model_name': model_type.upper()
                            }
                        pass
                    else:
                        print(f"✅ Loaded existing {model_type} for {sensor} (skip retrain)")
                    continue
                except Exception as e:
                    print(f"Failed to load existing {model_type} for {sensor}: {e}; will retrain")
            print(f"Training {model_type} for {sensor} ...")
            if args.generate_plots:
                result = run_calibration_pipeline(data_path, sensor, model_type=model_type, return_predictions=True)
                model, history, metrics, predictions, artifacts = result
                # Store predictions for plotting
                if sensor not in predictions_for_plots:
                    predictions_for_plots[sensor] = {}
                predictions_for_plots[sensor] = {
                    'test': {
                        'y_true': predictions['test']['y_true'],
                        'y_pred': predictions['test']['y_pred'],
                        'metrics': metrics['test']
                    },
                    'model_name': model_type.upper()
                }
            else:
                model, history, metrics, artifacts = run_calibration_pipeline(data_path, sensor, model_type=model_type, return_predictions=False)

            print(f"✅ {model_type.upper()}:")
            print(f"   TRAIN: R²={metrics['train'][0]:.4f}, RMSE={metrics['train'][1]:.4f}, MAE={metrics['train'][2]:.4f}")
            print(f"   VAL:   R²={metrics['val'][0]:.4f}, RMSE={metrics['val'][1]:.4f}, MAE={metrics['val'][2]:.4f}")
            print(f"   TEST:  R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")
            try:
                save_model(model, sensor, model_type, metrics, is_deep=is_deep, artifacts=artifacts)
            except Exception as e:
                print(f"Failed to save model {model_type} for {sensor}: {e}")
            
    print("\nSaved models overview:")
    print(json.dumps(load_all_saved_models(), indent=2))

    # Generate scatter plots if requested
    if args.generate_plots and predictions_for_plots:
        print(f"\n{'='*80}")
        print("GENERATING SCATTER PLOTS")
        print(f"{'='*80}")
        create_scatter_plot(predictions_for_plots, output_path=args.plot_output,
                          title="Traditional ML Calibration Performance")
        print(f"✅ Scatter plots generated!")

    # Generate Section 4.4 figures
    if args.generate_learning_curves:
        print(f"\n{'='*80}")
        print("GENERATING FIGURE 4.11 - BOTH OPTIONS")
        print(f"{'='*80}")
        # dl_models = ['lstm', 'transformer']
        dl_models = ['lstm_transformer']
        # Option 1: All on one page
        output_path = "figure_4_19_option1_all_models.png"
        plot_learning_curves_option1(data_path, args.sensors, dl_models, output_path)
        
        # Option 2: Separate pages
        plot_learning_curves_option2(data_path, args.sensors, dl_models)

    if args.generate_temporal_analysis:
        print(f"\n{'='*80}")
        print("GENERATING FIGURE 4.12 - BOTH OPTIONS")
        print(f"{'='*80}")
        dl_models = ['lstm', 'transformer']
        #dl_models = ['lstm_transformer']
        # Option 1: One sensor, all models
        plot_temporal_analysis_option1(data_path, args.temporal_sensor, dl_models,
                                    start_idx=args.temporal_start)
        
        # Option 2: All sensors, each with all models
        plot_temporal_analysis_option2(data_path, args.sensors, dl_models,
                                    start_idx=args.temporal_start)

    if args.print_learning_summary:
        print(f"\n{'='*80}")
        print("PRINTING LEARNING CURVE STATISTICS")
        print(f"{'='*80}")
        dl_models = ['lstm', 'transformer', 'lstm_transformer']
        extract_learning_curve_stats(data_path, args.sensors, dl_models)

    # # dl_models = ['lstm_transformer']
    # # plot_learning_curves_option2(data_path, args.sensors, dl_models)
    # dl_models = ['lstm', 'transformer', 'lstm_transformer']
    # extract_learning_curve_stats(data_path, args.sensors, dl_models)
    compute_seasonal_metrics(data_path, args.sensors, args.models)
if __name__ == "__main__":
    main()
